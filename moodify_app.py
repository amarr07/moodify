"""
moodify_app.py

Flask web application for mood-based music recommendation with Spotify integration.

This application:
1. Provides a web interface for mood selection
2. Loads predictions and filters tracks by selected mood
3. Displays playlist recommendations
4. Integrates with Spotify API for playlist creation using Spotipy
5. Handles errors with clear user messages
"""

from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
import pandas as pd
import pickle
import os
import logging
import spotipy
from spotipy.oauth2 import SpotifyOAuth
import uuid
import json

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
app.secret_key = os.environ.get('FLASK_SECRET_KEY', 'moodify-secret-key-change-in-production')

# Supported moods - must match other scripts
SUPPORTED_MOODS = ['excited', 'happy', 'calm', 'tired', 'bored', 'sad', 'nervous', 'angry', 'stressed']

def load_credentials():
    """
    Load Spotify credentials from credentials.json file.
    
    Returns:
        dict: Credentials dictionary or None if not found
    """
    credentials_file = "credentials.json"
    
    if not os.path.exists(credentials_file):
        logger.warning("credentials.json file not found")
        return None
    
    try:
        with open(credentials_file, 'r') as f:
            credentials = json.load(f)
        
        spotify_creds = credentials.get('spotify', {})
        if not all(key in spotify_creds for key in ['client_id', 'client_secret', 'redirect_uri']):
            logger.error("Missing required Spotify credentials in credentials.json")
            return None
        
        logger.info("Spotify credentials loaded from credentials.json")
        return spotify_creds
        
    except Exception as e:
        logger.error(f"Error loading credentials: {str(e)}")
        return None

# Load Spotify credentials
spotify_credentials = load_credentials()

# Spotify API configuration - prioritize credentials.json, fallback to environment variables
if spotify_credentials:
    SPOTIFY_CLIENT_ID = spotify_credentials['client_id']
    SPOTIFY_CLIENT_SECRET = spotify_credentials['client_secret']
    SPOTIFY_REDIRECT_URI = spotify_credentials['redirect_uri']
else:
    SPOTIFY_CLIENT_ID = os.environ.get('SPOTIFY_CLIENT_ID')
    SPOTIFY_CLIENT_SECRET = os.environ.get('SPOTIFY_CLIENT_SECRET')
    SPOTIFY_REDIRECT_URI = os.environ.get('SPOTIFY_REDIRECT_URI', 'http://localhost:5000/callback')

# Global variables for loaded data
predictions_df = None
model_package = None

def load_predictions():
    """
    Loads prediction data from CSV file.
    
    Returns:
        pd.DataFrame or None: Loaded predictions or None if failed
    """
    global predictions_df
    
    predictions_file = "output/predictions.csv"
    
    if not os.path.exists(predictions_file):
        logger.error(f"Predictions file not found: {predictions_file}")
        logger.info("Please run training_model.py first to generate predictions")
        return None
    
    try:
        predictions_df = pd.read_csv(predictions_file)
        logger.info(f"Loaded {len(predictions_df)} tracks from predictions")
        
        # Validate predictions data
        if 'predicted_mood' not in predictions_df.columns:
            logger.error("Predictions file missing 'predicted_mood' column")
            return None
        
        # Count available predictions by mood
        mood_counts = predictions_df['predicted_mood'].value_counts()
        logger.info(f"Available predictions by mood: {mood_counts.to_dict()}")
        
        return predictions_df
        
    except Exception as e:
        logger.error(f"Error loading predictions: {str(e)}")
        return None

def load_model():
    """
    Loads trained model and preprocessing objects.
    
    Returns:
        dict or None: Model package or None if failed
    """
    global model_package
    
    model_file = "model/decision_tree.pkl"
    
    if not os.path.exists(model_file):
        logger.warning(f"Model file not found: {model_file}")
        logger.info("Model loading skipped - predictions will be used from CSV only")
        return None
    
    try:
        with open(model_file, 'rb') as f:
            model_package = pickle.load(f)
        
        logger.info("Model loaded successfully")
        return model_package
        
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        return None

def get_spotify_client():
    """
    Creates and returns a Spotify client if credentials are available.
    
    Returns:
        spotipy.Spotify or None: Spotify client or None if not configured
    """
    if not SPOTIFY_CLIENT_ID or not SPOTIFY_CLIENT_SECRET:
        logger.warning("Spotify credentials not configured")
        return None
    
    try:
        scope = "playlist-modify-public playlist-modify-private"
        sp_oauth = SpotifyOAuth(
            client_id=SPOTIFY_CLIENT_ID,
            client_secret=SPOTIFY_CLIENT_SECRET,
            redirect_uri=SPOTIFY_REDIRECT_URI,
            scope=scope,
            cache_path=None  # Don't cache tokens
        )
        
        # Check if we have a valid token in session
        token_info = session.get('token_info')
        if token_info:
            sp = spotipy.Spotify(auth=token_info['access_token'])
            return sp
        
        return None
        
    except Exception as e:
        logger.error(f"Error creating Spotify client: {str(e)}")
        return None

def filter_tracks_by_mood(mood):
    """
    Filters tracks by the selected mood.
    
    Args:
        mood (str): Selected mood
        
    Returns:
        pd.DataFrame: Filtered tracks or empty DataFrame
    """
    global predictions_df
    
    if predictions_df is None:
        logger.error("Predictions not loaded")
        return pd.DataFrame()
    
    if mood not in SUPPORTED_MOODS:
        logger.error(f"Unsupported mood: {mood}")
        return pd.DataFrame()
    
    # Filter tracks with predicted mood matching selection
    filtered_tracks = predictions_df[predictions_df['predicted_mood'] == mood].copy()
    
    # Remove tracks with missing essential information
    essential_columns = ['track_name', 'artist_name']
    for col in essential_columns:
        if col in filtered_tracks.columns:
            filtered_tracks = filtered_tracks.dropna(subset=[col])
    
    logger.info(f"Found {len(filtered_tracks)} tracks for mood: {mood}")
    return filtered_tracks

@app.route('/')
def index():
    """
    Home page with mood selection interface.
    """
    # Check if predictions are available
    if predictions_df is None:
        error_message = "Prediction data not available. Please run training_model.py first."
        return render_template('index.html', 
                             moods=SUPPORTED_MOODS, 
                             error=error_message)
    
    # Get mood distribution for display
    mood_counts = predictions_df['predicted_mood'].value_counts().to_dict()
    
    return render_template('index.html', 
                         moods=SUPPORTED_MOODS, 
                         mood_counts=mood_counts)

@app.route('/recommend', methods=['POST'])
def recommend():
    """
    Generates playlist recommendations based on selected mood.
    """
    selected_mood = request.form.get('mood')
    
    if not selected_mood:
        flash('Please select a mood.', 'error')
        return redirect(url_for('index'))
    
    if selected_mood not in SUPPORTED_MOODS:
        flash(f'Invalid mood selection: {selected_mood}', 'error')
        return redirect(url_for('index'))
    
    # Filter tracks by mood
    recommended_tracks = filter_tracks_by_mood(selected_mood)
    
    if recommended_tracks.empty:
        flash(f'No suitable tracks found for the selected mood: {selected_mood}', 'warning')
        return redirect(url_for('index'))
    
    # Limit to top 20 recommendations
    recommended_tracks = recommended_tracks.head(20)
    
    # Store recommendations in session for playlist creation
    session['recommended_tracks'] = recommended_tracks.to_dict('records')
    session['selected_mood'] = selected_mood
    
    return render_template('index.html', 
                         moods=SUPPORTED_MOODS,
                         recommended_tracks=recommended_tracks.to_dict('records'),
                         selected_mood=selected_mood,
                         show_spotify_button=bool(SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET))

@app.route('/spotify_auth')
def spotify_auth():
    """
    Initiates Spotify OAuth flow.
    """
    if not SPOTIFY_CLIENT_ID or not SPOTIFY_CLIENT_SECRET:
        flash('Spotify integration not configured. Please set environment variables.', 'error')
        return redirect(url_for('index'))
    
    try:
        scope = "playlist-modify-public playlist-modify-private"
        sp_oauth = SpotifyOAuth(
            client_id=SPOTIFY_CLIENT_ID,
            client_secret=SPOTIFY_CLIENT_SECRET,
            redirect_uri=SPOTIFY_REDIRECT_URI,
            scope=scope,
            cache_path=None
        )
        
        auth_url = sp_oauth.get_authorize_url()
        return redirect(auth_url)
        
    except Exception as e:
        logger.error(f"Error initiating Spotify auth: {str(e)}")
        flash('Error connecting to Spotify. Please try again.', 'error')
        return redirect(url_for('index'))

@app.route('/callback')
def spotify_callback():
    """
    Handles Spotify OAuth callback and creates playlist.
    """
    code = request.args.get('code')
    
    if not code:
        flash('Spotify authorization failed.', 'error')
        return redirect(url_for('index'))
    
    try:
        scope = "playlist-modify-public playlist-modify-private"
        sp_oauth = SpotifyOAuth(
            client_id=SPOTIFY_CLIENT_ID,
            client_secret=SPOTIFY_CLIENT_SECRET,
            redirect_uri=SPOTIFY_REDIRECT_URI,
            scope=scope,
            cache_path=None
        )
        
        # Get token
        token_info = sp_oauth.get_access_token(code)
        session['token_info'] = token_info
        
        # Create Spotify client
        sp = spotipy.Spotify(auth=token_info['access_token'])
        
        # Get user info
        user = sp.current_user()
        user_id = user['id']
        
        # Get recommended tracks from session
        recommended_tracks = session.get('recommended_tracks', [])
        selected_mood = session.get('selected_mood', 'unknown')
        
        if not recommended_tracks:
            flash('No tracks to add to playlist. Please select a mood first.', 'warning')
            return redirect(url_for('index'))
        
        # Create playlist
        playlist_name = f"Moodify - {selected_mood.title()} Vibes"
        playlist_description = f"Playlist generated by Moodify for {selected_mood} mood"
        
        playlist = sp.user_playlist_create(
            user=user_id,
            name=playlist_name,
            description=playlist_description,
            public=False
        )
        
        # Search for tracks on Spotify and add to playlist
        track_uris = []
        tracks_added = 0
        tracks_not_found = 0
        
        for track in recommended_tracks:
            track_name = track.get('track_name', '')
            artist_name = track.get('artist_name', '')
            
            if not track_name or not artist_name:
                tracks_not_found += 1
                continue
            
            # Search for track on Spotify
            query = f"track:{track_name} artist:{artist_name}"
            results = sp.search(q=query, type='track', limit=1)
            
            if results['tracks']['items']:
                track_uri = results['tracks']['items'][0]['uri']
                track_uris.append(track_uri)
                tracks_added += 1
            else:
                logger.warning(f"Track not found on Spotify: {track_name} by {artist_name}")
                tracks_not_found += 1
        
        # Add tracks to playlist
        if track_uris:
            sp.playlist_add_items(playlist['id'], track_uris)
            flash(f'Playlist "{playlist_name}" created successfully with {tracks_added} tracks!', 'success')
            
            if tracks_not_found > 0:
                flash(f'Note: {tracks_not_found} tracks could not be found on Spotify.', 'info')
        else:
            flash('No tracks could be found on Spotify for this playlist.', 'warning')
        
        return redirect(url_for('index'))
        
    except Exception as e:
        logger.error(f"Error creating Spotify playlist: {str(e)}")
        flash('Error creating Spotify playlist. Please try again.', 'error')
        return redirect(url_for('index'))

@app.route('/health')
def health_check():
    """
    Health check endpoint for monitoring.
    
    Returns:
        dict: System status information
    """
    status = {
        'status': 'healthy',
        'predictions_loaded': predictions_df is not None,
        'model_loaded': model_package is not None,
        'spotify_configured': bool(SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET)
    }
    
    if predictions_df is not None:
        status['total_tracks'] = len(predictions_df)
        status['mood_distribution'] = predictions_df['predicted_mood'].value_counts().to_dict()
    
    return jsonify(status)

@app.errorhandler(404)
def not_found_error(error):
    """Custom 404 error handler."""
    return render_template('index.html', 
                         moods=SUPPORTED_MOODS, 
                         error="Page not found"), 404

@app.errorhandler(500)
def internal_error(error):
    """Custom 500 error handler."""
    logger.error(f"Internal server error: {str(error)}")
    return render_template('index.html', 
                         moods=SUPPORTED_MOODS, 
                         error="Internal server error. Please try again."), 500

def initialize_app():
    """
    Initializes the application by loading data and model.
    """
    logger.info("Initializing Moodify application...")
    
    # Load predictions
    if load_predictions() is None:
        logger.warning("Failed to load predictions - some features will be unavailable")
    
    # Load model (optional)
    load_model()
    
    # Check Spotify configuration
    if SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET:
        logger.info("Spotify integration configured")
    else:
        logger.warning("Spotify integration not configured (missing environment variables)")
    
    logger.info("Application initialization completed")

if __name__ == '__main__':
    # Initialize the application
    initialize_app()
    
    # Run the Flask app
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('FLASK_DEBUG', 'False').lower() in ['true', '1']
    
    logger.info(f"Starting Moodify web application on port {port}")
    app.run(host='0.0.0.0', port=port, debug=debug)
