============================================================
  Smart Sorting: Transfer Learning for Identifying
  Rotten Fruits and Vegetables
============================================================

DESCRIPTION
-----------
This project uses a VGG16 deep learning model (transfer
learning) to classify 28 classes of healthy and rotten
fruits and vegetables. A Flask web application provides
a user-friendly interface to upload images and receive
instant predictions.

TECH STACK
----------
- Python 3.8+
- TensorFlow / Keras (VGG16)
- Flask
- Pillow (image processing)
- NumPy

FOLDER STRUCTURE
----------------
SmartSorting/
|-- static/
|   |-- assets/
|   |-- forms/
|   |-- uploads/
|-- templates/
|   |-- index.html
|   |-- inspect.html
|   |-- output.html
|-- app.py
|-- model_training.py
|-- healthy_vs_rotten.h5   (generated after training)
|-- requirements.txt
|-- Readme.txt

SETUP INSTRUCTIONS
------------------
1. Install Python 3.8 or higher.

2. (Recommended) Create a virtual environment:
       python -m venv venv
       venv\Scripts\activate        (Windows)
       source venv/bin/activate     (macOS/Linux)

3. Install dependencies:
       pip install -r requirements.txt

TRAINING THE MODEL
------------------
1. Download the Kaggle Fruits & Vegetables dataset with
   28 class subfolders (e.g. Apple_healthy, Apple_rotten, ...)

2. Run the training script:
       python model_training.py

3. When prompted, enter the path to the dataset directory.

4. After training completes, the best model is saved as:
       healthy_vs_rotten.h5

RUNNING THE WEB APPLICATION
----------------------------
1. Make sure healthy_vs_rotten.h5 exists in the project folder.

2. Start the Flask server:
       python app.py

3. Open your browser and navigate to:
       http://127.0.0.1:5000/

4. Click "Get Started", upload an image, and click "Predict".

SUPPORTED CLASSES (28)
----------------------
Apple_healthy       Apple_rotten
Banana_healthy      Banana_rotten
Bellpepper_healthy  Bellpepper_rotten
Carrot_healthy      Carrot_rotten
Cucumber_healthy    Cucumber_rotten
Grape_healthy       Grape_rotten
Guava_healthy       Guava_rotten
Jujube_healthy      Jujube_rotten
Lemon_healthy       Lemon_rotten
Mango_healthy       Mango_rotten
Orange_healthy      Orange_rotten
Pomegranate_healthy Pomegranate_rotten
Potato_healthy      Potato_rotten
Strawberry_healthy  Strawberry_rotten
Tomato_healthy      Tomato_rotten

============================================================
