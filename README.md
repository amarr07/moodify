# Moodify - Music Mood Recommendation System

Moodify is a Python application that analyzes music data to determine the mood of tracks and provides personalized recommendations based on user mood. It uses audio features, genre analysis, and a Decision Tree model to match songs to moods and enables playlist creation through the Spotify API.

## Features

- **Mood Analysis**: Assigns mood labels to tracks based on audio features and genre
- **Machine Learning**: Uses Decision Tree classification to predict moods
- **Web Interface**: Clean, responsive Flask web application with Bootstrap styling
- **Spotify Integration**: Creates playlists directly in your Spotify account
- **9 Mood Categories**: excited, happy, calm, tired, bored, sad, nervous, angry, stressed
- **Real Data Only**: No synthetic data or placeholder responses - all recommendations based on actual model predictions

## Prerequisites

- Python 3.11
- Spotify Developer Account (optional, for playlist creation)

## Installation

1. **Clone or download the project:**
   ```bash
   cd moodify
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up Spotify API (Option 1 - Recommended):**
   Create a `credentials.json` file in the project root:
   ```json
   {
     "spotify": {
       "client_id": "your_client_id_here",
       "client_secret": "your_client_secret_here",
       "redirect_uri": "http://localhost:8080/callback"
     }
   }
   ```

4. **Set up Spotify API (Option 2 - Environment Variables):**
   ```bash
   export SPOTIFY_CLIENT_ID="your_client_id"
   export SPOTIFY_CLIENT_SECRET="your_client_secret"
   export SPOTIFY_REDIRECT_URI="http://localhost:8080/callback"
   ```

   **Note**: credentials.json takes priority over environment variables.

## Usage

### Step 1: Calculate Mood Scores

Process your music data to assign mood labels:

```bash
python calculate_mood_score.py
```

This script:
- Reads audio feature data from `data/training_data.csv` and `data/testing_data.csv`
- Calculates numerical mood scores based on features (valence, energy, tempo, etc.)
- Assigns mood labels using genre-based refinement rules
- Outputs processed data with new `mood` column

**Required CSV columns:**
- `valence` (0.0-1.0): Musical positiveness
- `energy` (0.0-1.0): Perceptual measure of intensity
- `tempo` (BPM): Usually 50-200
- `danceability` (0.0-1.0): How suitable for dancing
- `acousticness` (0.0-1.0): Acoustic vs electric
- `speechiness` (0.0-1.0): Presence of spoken words
- `liveness` (0.0-1.0): Presence of audience
- `genre` (optional): Music genre for refinement

### Step 2: Train the Model

Train the Decision Tree classifier:

```bash
python training_model.py
```

This script:
- Loads processed data with mood labels
- Trains a Decision Tree Classifier
- Evaluates model performance
- Saves predictions to `output/predictions.csv`
- Saves trained model to `model/decision_tree.pkl`

### Step 3: Run the Web Application

Start the Flask web server:

```bash
python moodify_app.py
```

Visit `http://localhost:5000` in your browser to:
- Select your current mood
- View recommended tracks based on model predictions
- Create Spotify playlists (if configured)

## Project Structure

```
moodify/
├── calculate_mood_score.py      # Mood assignment script
├── training_model.py           # Model training script
├── moodify_app.py              # Flask web application
├── model/
│   └── decision_tree.pkl       # Saved model artifact
├── data/
│   ├── training_data.csv       # Training dataset
│   ├── testing_data.csv        # Testing dataset
│   ├── training_data_with_mood.csv  # Processed training data
│   └── testing_data_with_mood.csv   # Processed testing data
├── output/
│   └── predictions.csv         # Model predictions
├── static/
│   └── favicon.ico            # Website icon
├── templates/
│   └── index.html             # Web interface template
├── requirements.txt           # Python dependencies
└── README.md                 # This file
```

## API Endpoints

- `GET /` - Home page with mood selection
- `POST /recommend` - Generate recommendations for selected mood
- `GET /spotify_auth` - Initiate Spotify OAuth flow
- `GET /callback` - Handle Spotify OAuth callback
- `GET /health` - Health check endpoint

## Environment Variables

**Note**: If you use `credentials.json`, these environment variables are optional.

- `SPOTIFY_CLIENT_ID` - Your Spotify app client ID (fallback if not in credentials.json)
- `SPOTIFY_CLIENT_SECRET` - Your Spotify app client secret (fallback if not in credentials.json)
- `SPOTIFY_REDIRECT_URI` - OAuth redirect URI (fallback, default: http://localhost:5000/callback)
- `FLASK_SECRET_KEY` - Flask session secret key
- `FLASK_DEBUG` - Enable debug mode (True/False)
- `PORT` - Server port (default: 5000)

## Data Requirements

### Input Data Format

Your CSV files must contain these columns:
- `track_name` - Name of the track
- `artist_name` - Name of the artist
- `valence` - Musical positiveness (0.0 to 1.0)
- `energy` - Intensity and power (0.0 to 1.0)
- `tempo` - BPM (typically 50-200)
- `danceability` - How suitable for dancing (0.0 to 1.0)
- `acousticness` - Acoustic vs electric (0.0 to 1.0)
- `speechiness` - Presence of spoken words (0.0 to 1.0)
- `liveness` - Presence of audience (0.0 to 1.0)
- `genre` - Music genre (optional)

### Mood Mapping

The system uses these 9 mood categories:
- **excited** - High energy, high valence
- **happy** - High valence, moderate energy
- **calm** - Low energy, acoustic, moderate valence
- **tired** - Low energy, low tempo
- **bored** - Low energy, low valence, low danceability
- **sad** - Low valence, low energy, acoustic
- **nervous** - High energy, low valence, fast tempo
- **angry** - High energy, low valence, fast tempo
- **stressed** - High energy, low valence, high speechiness

## Error Handling

The application includes comprehensive error handling:
- **Missing Data**: Clear error messages when required data is unavailable
- **Invalid Input**: Validation of user input and data formats
- **Spotify Errors**: Graceful handling of OAuth and API failures
- **Model Errors**: Fallback behavior when model loading fails

## Troubleshooting

### No Recommendations Found
- Ensure `training_model.py` has been run successfully
- Check that `output/predictions.csv` exists and contains data
- Verify your mood selection matches available predictions

### Spotify Integration Issues
- Verify environment variables are set correctly
- Check that redirect URI matches your Spotify app settings
- Ensure your Spotify app has proper permissions

### Data Processing Errors
- Verify CSV files contain all required columns
- Check for missing values in audio features
- Ensure numeric columns contain valid float values

## License

This project is for educational and personal use. Spotify integration requires compliance with Spotify's Terms of Service.

## Contributing

When contributing to this project:
1. Follow the anti-hallucination policy - use only real data
2. Maintain the 9-mood constraint
3. Ensure all functions validate input data
4. Add comprehensive error handling
5. Document any new features thoroughly

## Support

For issues and questions:
1. Check the error logs for specific error messages
2. Verify all prerequisites are installed
3. Ensure data files are in the correct format
4. Check Spotify API configuration if using playlist features
