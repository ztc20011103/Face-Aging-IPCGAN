import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import cv2
from tensorflow.keras.applications.inception_v3 import preprocess_input
import tensorflow as tf
import numpy as np
from scipy.linalg import sqrtm

# Load InceptionV3 for FID and Inception Score calculations
def get_inception_model():
    """
    Load the InceptionV3 model pre-trained on ImageNet.
    The model outputs features from the penultimate layer (pooling layer).
    """
    base_model = tf.keras.applications.InceptionV3(include_top=False, pooling='avg', input_shape=(299, 299, 3))
    return base_model


def preprocess_images(images):
    """
    Preprocess images for InceptionV3.
    Resize to 299x299 and apply InceptionV3 preprocessing.
    """
    images_resized = []
    for img in images:
        img_resized = cv2.resize(img.astype("float32"), (299, 299))
        images_resized.append(img_resized)

    images_resized = np.stack(images_resized, axis=0)
    images_resized = preprocess_input(images_resized)  
    return images_resized


def calculate_fid(real_images, fake_images, model):
    """
    Calculate Fréchet Inception Distance (FID).
    :param real_images: Numpy array of real images [N, H, W, C]
    :param fake_images: Numpy array of fake images [N, H, W, C]
    :param model: Pre-trained InceptionV3 model
    :return: FID score
    """
    real_images = preprocess_images(real_images)
    fake_images = preprocess_images(fake_images)

    # Extract features
    real_features = model.predict(real_images, batch_size=32)
    fake_features = model.predict(fake_images, batch_size=32)

    # Calculate mean and covariance of features
    mu1, sigma1 = np.mean(real_features, axis=0), np.cov(real_features, rowvar=False)
    mu2, sigma2 = np.mean(fake_features, axis=0), np.cov(fake_features, rowvar=False)

    # Compute FID
    diff = mu1 - mu2
    covmean, _ = sqrtm(sigma1.dot(sigma2), disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2 * covmean)
    return fid


def calculate_inception_score(images, model, splits=10):
    """
    Calculate Inception Score.
    :param images: Numpy array of images [N, H, W, C]
    :param model: Pre-trained InceptionV3 model
    :param splits: Number of splits for the score calculation
    :return: Tuple (mean, std) of the Inception Score
    """
    images = preprocess_images(images)
    preds = model.predict(images, batch_size=32)  

    preds = preds.astype(np.float64)
    preds = preds - np.max(preds, axis=1, keepdims=True)  
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(exp_preds, axis=1, keepdims=True)  

    scores = []
    split_size = len(preds) // splits
    for i in range(splits):
        part = preds[i * split_size:(i + 1) * split_size]
        # p(y|x)
        pyx = part
        # p(y)
        py = np.mean(pyx, axis=0, keepdims=True)
        kl_div = pyx * (np.log(pyx + 1e-10) - np.log(py + 1e-10))
        scores.append(np.exp(np.mean(np.sum(kl_div, axis=1))))
    return np.mean(scores), np.std(scores)


def load_images_from_dir(directory, target_size=(299, 299), suffixes=None):
    """
    Load all images from a directory and resize them to the target size.
    Optionally filter filenames by suffixes (e.g. _1/_2/_3/_4).
    :param directory: Path to the directory containing images
    :param target_size: Target size of the images (height, width)
    :param suffixes: list/tuple of suffixes for the *basename* (without extension),
                     e.g. ('_1', '_2', '_3', '_4')
    :return: Numpy array of images
    """
    import os
    from tensorflow.keras.preprocessing.image import load_img, img_to_array

    images = []
    for filename in os.listdir(directory):
        if not filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue

        if suffixes is not None:
            base, ext = os.path.splitext(filename)
            if not any(base.endswith(suf) for suf in suffixes):
                continue

        img_path = os.path.join(directory, filename)
        img = load_img(img_path, target_size=target_size)
        img = img_to_array(img)
        images.append(img)

    print(f"Loaded {len(images)} images from {directory}")
    return np.array(images)


def evaluate_metrics(real_image_dir, fake_image_dir):
    """
    Load real and fake images, then calculate FID and Inception Score.
    :param real_image_dir: Path to directory with real images
    :param fake_image_dir: Path to directory with generated images
    """
    real_images = load_images_from_dir(real_image_dir)

    fake_images = load_images_from_dir(
        fake_image_dir,
        suffixes=('_1', '_2', '_3', '_4')
    )

    model = get_inception_model()

    print("Calculating FID...")
    fid_score = calculate_fid(real_images, fake_images, model)
    print(f"FID Score: {fid_score}")

    print("Calculating Inception Score...")
    inception_mean, inception_std = calculate_inception_score(fake_images, model)
    print(f"Inception Score: Mean = {inception_mean}, Std = {inception_std}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate FID and Inception Score.")
    parser.add_argument('--real_image_dir', type=str, required=True, help="Path to real images directory.")
    parser.add_argument('--fake_image_dir', type=str, required=True, help="Path to generated images directory.")

    args = parser.parse_args()

    evaluate_metrics(args.real_image_dir, args.fake_image_dir)