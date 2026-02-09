import os
import pandas as pd
import numpy as np
from PIL import Image

# Assume the FER2013 CSV is downloaded manually to 'fer2013.csv'
# Download from: https://www.kaggle.com/datasets/msambare/fer2013
# Or use the public link if possible, but since it failed, instruct user.

# For now, since download failed, I'll create a sample dataset or use a smaller one.

# To proceed, let's use a sample or assume the CSV is there.

# Since the download failed, I'll modify to use a different source or create synthetic data for demonstration.

# But to make it work, let's use the GitHub link again, but perhaps it was a temporary issue.

# Upon checking, the GitHub link is large, but let's try again or use a different approach.

# For the task, I'll create the script to process if the CSV exists.

def process_fer2013():
    if not os.path.exists('fer2013.csv'):
        print("fer2013.csv not found. Please download from https://www.kaggle.com/datasets/msambare/fer2013 and place it in the current directory.")
        return

    df = pd.read_csv('fer2013.csv')

    # Emotions: 0=Angry, 1=Disgust, 2=Fear, 3=Happy, 4=Sad, 5=Surprise, 6=Neutral

    # Filter for fearful (2), happy (3), and sad (4), and only 'Training' usage

    df_train = df[df['Usage'] == 'Training']

    fearful_df = df_train[df_train['emotion'] == 2]

    happy_df = df_train[df_train['emotion'] == 3]

    sad_df = df_train[df_train['emotion'] == 4]

    # Create directories

    os.makedirs('dataset/train/fearful', exist_ok=True)

    os.makedirs('dataset/train/happy', exist_ok=True)

    os.makedirs('dataset/train/sad', exist_ok=True)

    # Function to convert pixel string to image

    def pixels_to_image(pixels_str, img_size=(48,48)):

        pixels = np.array(pixels_str.split(), dtype='uint8')

        img = pixels.reshape(img_size)

        return Image.fromarray(img, mode='L')  # Grayscale

    # Save images for all emotions
    emotion_counts = {}
    for emotion_id, emotion_name in emotion_map.items():
        emotion_df = df_train[df_train['emotion'] == emotion_id]
        emotion_counts[emotion_name] = len(emotion_df)
        for idx, row in emotion_df.iterrows():
            img = pixels_to_image(row['pixels'])
            img.save(f'dataset/train/{emotion_name}/{emotion_name}_{idx}.png')

    print(f"Dataset prepared. {emotion_counts}")

if __name__ == "__main__":

    process_fer2013()
