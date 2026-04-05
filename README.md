#  Mathematical symbol image classifier
This project classifies mathematical symbols from images by loading images first, then extracts the features using 3 different techniques, which are HOG, LBP and raw pixels and trains classifiers using two machine learning algorithms, SVM and ANN. Then we test all combinations 3 features x 2 classifiers = 6 models and we present the accuracy, comparison table and confusion matrix.
I have made the project for educational purposes, however the project intrigued my interest and challenged me throughout the coding process which led me to publish it on github. 
This is for students who are just learning machine learning and if they need help with how to implement these techniques and how the code should look. Not only for the students, it is my demonstration and achievement that this is officially my first machine learning project.
# Installation and Setup
- Clone the repository to your desktop
- python -m venv .venv - this is for creating an environment
- .venv\Scripts\activate (Windows) - activating the environment
- packages : pip install -r requirements.txt
- check all the folders (4/,b/,cos/, etc.)
- final step : run the python classifier.py
# After setup 
- run python classifier.py
It will load 50 images from every symbol folders, extracts the features using the 3 techniques, train SVM and ANN models on each features, displays comparison table and shows which model is the best. Lastly, it displays a confusion matrix for the best model
# Structure
classifier.py - the coding part with the classes and the function 
metadata.json - basically the dataset
requirements.txt - list of python libraries and packagers
The required folders
# Result 
6 combinations : 
- SVM + HOG features
- SVM + LBP features
- SVM + Raw pixel features
- ANN + HOG features
- ANN + LBP features
- ANN + Raw pixel features
