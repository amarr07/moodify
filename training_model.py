"""
training_model.py

Trains a Decision Tree model on labeled data to predict moods and saves predictions.

This script:
1. Loads training and testing datasets with mood labels
2. Performs preprocessing (normalization, encoding, handling missing values)
3. Trains a Decision Tree Classifier using scikit-learn
4. Evaluates model performance on testing data
5. Saves predictions to output/predictions.csv
6. Saves trained model to model/decision_tree.pkl
7. Handles insufficient data with clear error messages
"""

import pandas as pd
import numpy as np
import pickle
import os
import sys
import logging
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings

# Suppress sklearn warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Supported moods - must match calculate_mood_score.py
SUPPORTED_MOODS = ['excited', 'happy', 'calm', 'tired', 'bored', 'sad', 'nervous', 'angry', 'stressed']

# Features used for training (audio features only)
FEATURE_COLUMNS = ['valence', 'energy', 'tempo', 'danceability', 'acousticness', 'speechiness', 'liveness']

def validate_dataset(df, dataset_name):
    """
    Validates that the dataset contains required columns and data.
    
    Args:
        df (pd.DataFrame): Dataset to validate
        dataset_name (str): Name of dataset for logging
        
    Returns:
        bool: True if valid, False otherwise
    """
    if df is None or df.empty:
        logger.error(f"{dataset_name} is empty or None")
        return False
    
    # Check for mood column
    if 'mood' not in df.columns:
        logger.error(f"{dataset_name} missing 'mood' column")
        logger.info("Please run calculate_mood_score.py first to generate mood labels")
        return False
    
    # Check for required feature columns
    missing_features = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing_features:
        logger.error(f"{dataset_name} missing required features: {missing_features}")
        return False
    
    # Check for valid moods
    unique_moods = df['mood'].unique()
    invalid_moods = [mood for mood in unique_moods if mood not in SUPPORTED_MOODS and pd.notna(mood)]
    if invalid_moods:
        logger.warning(f"{dataset_name} contains unsupported moods: {invalid_moods}")
    
    # Check for missing mood labels
    missing_mood_count = df['mood'].isna().sum()
    if missing_mood_count > 0:
        logger.warning(f"{dataset_name} has {missing_mood_count} tracks with missing mood labels")
    
    # Check minimum data requirements
    valid_mood_count = df['mood'].notna().sum()
    if valid_mood_count < 10:
        logger.error(f"{dataset_name} has insufficient labeled data ({valid_mood_count} tracks)")
        logger.error("Need at least 10 tracks with valid mood labels for training")
        return False
    
    logger.info(f"{dataset_name} validation passed: {len(df)} tracks, {valid_mood_count} with valid moods")
    return True

def preprocess_data(train_df, test_df):
    """
    Preprocesses training and testing data for model training.
    
    Args:
        train_df (pd.DataFrame): Training dataset
        test_df (pd.DataFrame): Testing dataset
        
    Returns:
        tuple: (X_train, y_train, X_test, y_test, scaler, label_encoder)
    """
    logger.info("Starting data preprocessing...")
    
    # Remove rows with missing mood labels
    train_df_clean = train_df.dropna(subset=['mood']).copy()
    test_df_clean = test_df.dropna(subset=['mood']).copy()
    
    logger.info(f"After removing missing moods: {len(train_df_clean)} training, {len(test_df_clean)} testing")
    
    # Filter for supported moods only
    train_df_clean = train_df_clean[train_df_clean['mood'].isin(SUPPORTED_MOODS)]
    test_df_clean = test_df_clean[test_df_clean['mood'].isin(SUPPORTED_MOODS)]
    
    logger.info(f"After filtering supported moods: {len(train_df_clean)} training, {len(test_df_clean)} testing")
    
    if len(train_df_clean) == 0:
        logger.error("No valid training data after preprocessing")
        return None, None, None, None, None, None
    
    # Extract features and target
    X_train = train_df_clean[FEATURE_COLUMNS].copy()
    y_train = train_df_clean['mood'].copy()
    X_test = test_df_clean[FEATURE_COLUMNS].copy()
    y_test = test_df_clean['mood'].copy()
    
    # Handle missing values in features
    for col in FEATURE_COLUMNS:
        # Fill missing values with median
        median_val = X_train[col].median()
        X_train[col].fillna(median_val, inplace=True)
        X_test[col].fillna(median_val, inplace=True)
        
        missing_train = X_train[col].isna().sum()
        missing_test = X_test[col].isna().sum()
        if missing_train > 0 or missing_test > 0:
            logger.warning(f"Feature '{col}': filled {missing_train} training, {missing_test} testing missing values")
    
    # Normalize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Encode mood labels
    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train)
    y_test_encoded = label_encoder.transform(y_test)
    
    logger.info(f"Features scaled and labels encoded")
    logger.info(f"Label classes: {list(label_encoder.classes_)}")
    
    return X_train_scaled, y_train_encoded, X_test_scaled, y_test_encoded, scaler, label_encoder

def train_decision_tree(X_train, y_train, label_encoder):
    """
    Trains a Decision Tree Classifier on the training data.
    
    Args:
        X_train (np.ndarray): Training features
        y_train (np.ndarray): Training labels (encoded)
        label_encoder (LabelEncoder): Label encoder for mood labels
        
    Returns:
        DecisionTreeClassifier: Trained model
    """
    logger.info("Training Decision Tree Classifier...")
    
    # Create and configure the model
    model = DecisionTreeClassifier(
        max_depth=10,           # Prevent overfitting
        min_samples_split=5,    # Minimum samples to split a node
        min_samples_leaf=2,     # Minimum samples in a leaf
        random_state=42,        # For reproducible results
        class_weight='balanced' # Handle class imbalance
    )
    
    # Train the model
    model.fit(X_train, y_train)
    
    # Perform cross-validation
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
    logger.info(f"Cross-validation accuracy: {cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': FEATURE_COLUMNS,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    logger.info("Feature importance:")
    for _, row in feature_importance.iterrows():
        logger.info(f"  {row['feature']}: {row['importance']:.3f}")
    
    return model

def evaluate_model(model, X_test, y_test, label_encoder):
    """
    Evaluates the trained model on test data.
    
    Args:
        model (DecisionTreeClassifier): Trained model
        X_test (np.ndarray): Test features
        y_test (np.ndarray): Test labels (encoded)
        label_encoder (LabelEncoder): Label encoder for mood labels
        
    Returns:
        tuple: (predictions, accuracy)
    """
    logger.info("Evaluating model performance...")
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    logger.info(f"Test accuracy: {accuracy:.3f}")
    
    # Detailed classification report
    mood_names = label_encoder.classes_
    report = classification_report(y_test, y_pred, target_names=mood_names, zero_division=0)
    logger.info(f"Classification Report:\n{report}")
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    logger.info(f"Confusion Matrix:\n{cm}")
    
    return y_pred, accuracy

def save_predictions(test_df, y_pred, label_encoder, output_file):
    """
    Saves predictions to output CSV file.
    
    Args:
        test_df (pd.DataFrame): Original test dataframe
        y_pred (np.ndarray): Predicted labels (encoded)
        label_encoder (LabelEncoder): Label encoder for mood labels
        output_file (str): Output file path
    """
    logger.info("Saving predictions...")
    
    # Create a copy of test data
    results_df = test_df.copy()
    
    # Decode predictions back to mood names
    predicted_moods = label_encoder.inverse_transform(y_pred)
    
    # Add predictions (only for rows that were actually predicted)
    results_df['predicted_mood'] = None
    
    # Filter for rows with valid moods (same filtering as in preprocessing)
    valid_mask = (results_df['mood'].notna()) & (results_df['mood'].isin(SUPPORTED_MOODS))
    valid_indices = results_df[valid_mask].index
    
    if len(valid_indices) == len(predicted_moods):
        results_df.loc[valid_indices, 'predicted_mood'] = predicted_moods
    else:
        logger.warning(f"Mismatch between valid rows ({len(valid_indices)}) and predictions ({len(predicted_moods)})")
    
    # Save to output file
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    results_df.to_csv(output_file, index=False)
    
    # Log prediction statistics
    prediction_counts = results_df['predicted_mood'].value_counts()
    logger.info(f"Prediction distribution: {prediction_counts.to_dict()}")
    logger.info(f"Predictions saved to {output_file}")

def save_model(model, scaler, label_encoder, model_file):
    """
    Saves the trained model and preprocessing objects.
    
    Args:
        model (DecisionTreeClassifier): Trained model
        scaler (StandardScaler): Feature scaler
        label_encoder (LabelEncoder): Label encoder
        model_file (str): Model file path
    """
    logger.info("Saving trained model...")
    
    # Package model with preprocessing objects
    model_package = {
        'model': model,
        'scaler': scaler,
        'label_encoder': label_encoder,
        'feature_columns': FEATURE_COLUMNS,
        'supported_moods': SUPPORTED_MOODS
    }
    
    # Save to pickle file
    os.makedirs(os.path.dirname(model_file), exist_ok=True)
    with open(model_file, 'wb') as f:
        pickle.dump(model_package, f)
    
    logger.info(f"Model saved to {model_file}")

def main():
    """
    Main function to train the model and generate predictions.
    """
    logger.info("Starting model training process")
    
    # Define file paths
    training_file = "data/training_data_with_mood.csv"
    testing_file = "data/testing_data_with_mood.csv"
    output_file = "output/predictions.csv"
    model_file = "model/decision_tree.pkl"
    
    # Check if input files exist
    if not os.path.exists(training_file):
        logger.error(f"Training data not found: {training_file}")
        logger.error("Please run calculate_mood_score.py first to generate mood labels")
        sys.exit(1)
    
    if not os.path.exists(testing_file):
        logger.error(f"Testing data not found: {testing_file}")
        logger.error("Please run calculate_mood_score.py first to generate mood labels")
        sys.exit(1)
    
    try:
        # Load datasets
        logger.info("Loading datasets...")
        train_df = pd.read_csv(training_file)
        test_df = pd.read_csv(testing_file)
        
        # Validate datasets
        if not validate_dataset(train_df, "Training data"):
            sys.exit(1)
        
        if not validate_dataset(test_df, "Testing data"):
            sys.exit(1)
        
        # Preprocess data
        X_train, y_train, X_test, y_test, scaler, label_encoder = preprocess_data(train_df, test_df)
        
        if X_train is None:
            logger.error("Data preprocessing failed")
            sys.exit(1)
        
        # Train model
        model = train_decision_tree(X_train, y_train, label_encoder)
        
        # Evaluate model
        y_pred, accuracy = evaluate_model(model, X_test, y_test, label_encoder)
        
        # Check if accuracy is reasonable
        if accuracy < 0.1:  # Less than 10% accuracy suggests serious problems
            logger.warning(f"Very low accuracy ({accuracy:.3f}). Model may not be reliable.")
        
        # Save predictions
        save_predictions(test_df, y_pred, label_encoder, output_file)
        
        # Save model
        save_model(model, scaler, label_encoder, model_file)
        
        logger.info(f"Model training completed successfully with {accuracy:.3f} accuracy")
        
    except Exception as e:
        logger.error(f"Error during model training: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
