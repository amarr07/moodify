"""
calculate_mood_score.py

Assigns mood labels to tracks based on audio features and genre.
Uses the 9 specified moods: excited, happy, calm, tired, bored, sad, nervous, angry, stressed.

This script:
1. Reads audio feature data from CSV files
2. Calculates numerical mood scores based on features
3. Assigns mood labels based on scores and genre rules
4. Outputs processed CSV with new 'mood' column
5. Handles missing data with clear error messages
"""

import pandas as pd
import numpy as np
import sys
import os
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Supported moods - do not modify this list
SUPPORTED_MOODS = ['excited', 'happy', 'calm', 'tired', 'bored', 'sad', 'nervous', 'angry', 'stressed']

# Required audio features for mood calculation
REQUIRED_FEATURES = ['valence', 'energy', 'tempo', 'danceability', 'acousticness', 'speechiness', 'liveness']

def validate_input_data(df):
    """
    Validates that the input DataFrame contains all required features.
    
    Args:
        df (pd.DataFrame): Input data frame to validate
        
    Returns:
        bool: True if valid, False otherwise
        
    Raises:
        SystemExit: If validation fails
    """
    if df is None or df.empty:
        logger.error("Input data is empty or None")
        return False
    
    missing_features = [feat for feat in REQUIRED_FEATURES if feat not in df.columns]
    if missing_features:
        logger.error(f"Missing required features: {missing_features}")
        logger.error(f"Required features: {REQUIRED_FEATURES}")
        logger.error(f"Available columns: {list(df.columns)}")
        return False
    
    # Check for missing values in required features
    for feature in REQUIRED_FEATURES:
        missing_count = df[feature].isna().sum()
        if missing_count > 0:
            logger.warning(f"Feature '{feature}' has {missing_count} missing values")
    
    return True

def calculate_mood_score(valence, energy, tempo, danceability, acousticness, speechiness, liveness):
    """
    Calculates a numerical mood score based on audio features.
    
    Args:
        valence (float): Musical positiveness (0.0 to 1.0)
        energy (float): Perceptual measure of intensity (0.0 to 1.0)
        tempo (float): BPM (typically 50-200)
        danceability (float): How suitable for dancing (0.0 to 1.0)
        acousticness (float): Acoustic vs electric (0.0 to 1.0)
        speechiness (float): Presence of spoken words (0.0 to 1.0)
        liveness (float): Presence of audience (0.0 to 1.0)
        
    Returns:
        dict: Mood scores for each mood category
    """
    # Normalize tempo to 0-1 range (assuming typical range 50-200 BPM)
    normalized_tempo = np.clip((tempo - 50) / 150, 0, 1)
    
    # Calculate mood scores based on feature combinations
    mood_scores = {
        'excited': (valence * 0.3 + energy * 0.4 + normalized_tempo * 0.2 + danceability * 0.1),
        'happy': (valence * 0.5 + energy * 0.2 + danceability * 0.2 + (1 - acousticness) * 0.1),
        'calm': (acousticness * 0.4 + (1 - energy) * 0.3 + (1 - normalized_tempo) * 0.2 + valence * 0.1),
        'tired': ((1 - energy) * 0.4 + (1 - normalized_tempo) * 0.3 + acousticness * 0.2 + (1 - valence) * 0.1),
        'bored': ((1 - energy) * 0.3 + (1 - valence) * 0.3 + (1 - danceability) * 0.2 + acousticness * 0.2),
        'sad': ((1 - valence) * 0.5 + (1 - energy) * 0.2 + acousticness * 0.2 + (1 - danceability) * 0.1),
        'nervous': (energy * 0.3 + (1 - valence) * 0.3 + normalized_tempo * 0.2 + speechiness * 0.2),
        'angry': (energy * 0.4 + (1 - valence) * 0.3 + normalized_tempo * 0.2 + (1 - acousticness) * 0.1),
        'stressed': (energy * 0.3 + (1 - valence) * 0.2 + normalized_tempo * 0.3 + speechiness * 0.1 + liveness * 0.1)
    }
    
    return mood_scores

def assign_mood_by_genre(genre, base_mood):
    """
    Refines mood assignment based on genre rules.
    
    Args:
        genre (str): Music genre
        base_mood (str): Initial mood assignment
        
    Returns:
        str: Refined mood assignment
    """
    if pd.isna(genre):
        return base_mood
    
    genre = str(genre).lower()
    
    # Genre-based mood refinement rules
    genre_mood_mapping = {
        'rock': ['angry', 'excited', 'stressed'],
        'pop': ['happy', 'excited'],
        'classical': ['calm', 'sad'],
        'jazz': ['calm', 'happy'],
        'electronic': ['excited', 'happy', 'nervous'],
        'hip-hop': ['angry', 'excited'],
        'country': ['sad', 'calm', 'happy'],
        'blues': ['sad', 'tired'],
        'reggae': ['calm', 'happy'],
        'folk': ['calm', 'sad'],
        'metal': ['angry', 'stressed'],
        'ambient': ['calm', 'tired'],
        'dance': ['excited', 'happy'],
        'punk': ['angry', 'stressed'],
        'indie': ['sad', 'nervous', 'bored']
    }
    
    # Check if genre suggests a specific mood adjustment
    for genre_key, suggested_moods in genre_mood_mapping.items():
        if genre_key in genre:
            if base_mood in suggested_moods:
                return base_mood  # Genre confirms the mood
            else:
                # Return the most likely mood for this genre
                return suggested_moods[0]
    
    return base_mood

def process_tracks(input_file, output_file):
    """
    Processes tracks from input CSV and assigns mood labels.
    
    Args:
        input_file (str): Path to input CSV file
        output_file (str): Path to output CSV file
        
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        # Check if input file exists
        if not os.path.exists(input_file):
            logger.error(f"Input file not found: {input_file}")
            return False
        
        # Read input data
        logger.info(f"Reading data from {input_file}")
        df = pd.read_csv(input_file)
        logger.info(f"Loaded {len(df)} tracks")
        
        # Validate input data
        if not validate_input_data(df):
            logger.error("Input data validation failed")
            return False
        
        # Calculate mood scores for each track
        logger.info("Calculating mood scores...")
        mood_assignments = []
        
        for idx, row in df.iterrows():
            # Check for missing values in this row
            missing_features = [feat for feat in REQUIRED_FEATURES if pd.isna(row[feat])]
            if missing_features:
                logger.warning(f"Track {idx} has missing features: {missing_features}. Skipping.")
                mood_assignments.append('unknown')
                continue
            
            # Calculate mood scores
            mood_scores = calculate_mood_score(
                valence=row['valence'],
                energy=row['energy'],
                tempo=row['tempo'],
                danceability=row['danceability'],
                acousticness=row['acousticness'],
                speechiness=row['speechiness'],
                liveness=row['liveness']
            )
            
            # Find the mood with highest score
            base_mood = max(mood_scores, key=mood_scores.get)
            
            # Refine based on genre if available
            genre = row.get('genre', None)
            final_mood = assign_mood_by_genre(genre, base_mood)
            
            mood_assignments.append(final_mood)
        
        # Add mood column to dataframe
        df['mood'] = mood_assignments
        
        # Log mood distribution
        mood_counts = df['mood'].value_counts()
        logger.info(f"Mood distribution: {mood_counts.to_dict()}")
        
        # Save processed data
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        df.to_csv(output_file, index=False)
        logger.info(f"Processed data saved to {output_file}")
        
        return True
        
    except Exception as e:
        logger.error(f"Error processing tracks: {str(e)}")
        return False

def main():
    """
    Main function to process training and testing data.
    """
    # Define file paths
    training_input = "data/training_data.csv"
    testing_input = "data/testing_data.csv"
    training_output = "data/training_data_with_mood.csv"
    testing_output = "data/testing_data_with_mood.csv"
    
    logger.info("Starting mood score calculation process")
    
    success_count = 0
    
    # Process training data
    if os.path.exists(training_input):
        logger.info("Processing training data...")
        if process_tracks(training_input, training_output):
            success_count += 1
        else:
            logger.error("Failed to process training data")
    else:
        logger.warning(f"Training data file not found: {training_input}")
    
    # Process testing data
    if os.path.exists(testing_input):
        logger.info("Processing testing data...")
        if process_tracks(testing_input, testing_output):
            success_count += 1
        else:
            logger.error("Failed to process testing data")
    else:
        logger.warning(f"Testing data file not found: {testing_input}")
    
    if success_count == 0:
        logger.error("No data files were processed successfully")
        sys.exit(1)
    
    logger.info(f"Mood calculation completed successfully for {success_count} file(s)")

if __name__ == "__main__":
    main()
