import json
import os
import numpy as np
from PIL import Image
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from skimage.feature import hog
from skimage.feature import local_binary_pattern
class first_load:
    def __init__(self, d_path, metadata_file_location):
        self.d_path = d_path
        self.metadata_file_location = metadata_file_location

    def loading_metadata(self):
        with open(self.metadata_file_location, 'r') as f:
            metadata = json.load(f)
            return metadata
    def loading_images(self,max_iteration_per_class = 100):
        metadata = self.loading_metadata()
        images = []
        labels = []
        for class_name  in metadata['classes']:
            file_list = metadata['classes'][class_name]['files']
            if max_iteration_per_class:
                file_list = file_list[:max_iteration_per_class]
            for file_name in file_list:
                path_image = os.path.join(self.d_path, class_name, file_name)
                image = Image.open(path_image)
                images.append(image)
                labels.append(class_name)
                
        return images, labels
class feature_extract:
    def __init__(self, image_size=(64, 64)):
        self.image_size = image_size
    def feature_hog_extract(self, image):
        two_sized_image = image.resize(self.image_size)
        gray_image = two_sized_image.convert('L')
        np_array = np.array(gray_image)
        hog_features = hog(np_array, 
                           orientations = 10,
                           pixels_per_cell = (8,8),
                           cells_per_block = (2,2))
        return hog_features
    def feature_lbp_extract(self, image):
        two_sized_image = image.resize(self.image_size)
        gray_image = two_sized_image.convert('L')
        np_array = np.array(gray_image)
        lbp = local_binary_pattern(np_array,
                                   P = 8,
                                   R = 1,
                                   method = 'uniform')
        hist, _ = np.histogram(lbp.ravel(),
                               bins = 10,
                               range = (0, 10))
        return hist
    def feature_raw_extract(self, image):
        two_sized_image = image.resize(self.image_size)
        gray_image = two_sized_image.convert('L')
        np_array = np.array(gray_image)
        flat = np_array.flatten()
        normalize = flat / 255.0
        return normalize
class classifying:
    def __init__(self):
        self.svm_model = None
        self.ann_model = None
        self.results = {}
    def train_svm(self,features,labels):
        X_train, X_test, Y_train, Y_test = train_test_split(features,labels,test_size= 0.2)
        self.svm_model = SVC()
        self.svm_model.fit(X_train, Y_train)
        prediction = self.svm_model.predict(X_test)
        accuracy = accuracy_score(Y_test, prediction)
        self.results['svm'] = accuracy
        print(f"SVM Accuracy: {accuracy:.2f}")
    def train_ann(self,features,labels):
        X_train, X_test, Y_train, Y_test = train_test_split(features,labels,test_size= 0.2)
        self.ann_model = MLPClassifier(
            hidden_layer_sizes=(100,50),
            max_iter= 1000,
            random_state=1
        )
        self.ann_model.fit(X_train, Y_train)
        prediction= self.ann_model.predict(X_test)
        accuracy = accuracy_score(Y_test, prediction)
        self.results['ann'] = accuracy
        print(f"ANN Accuracy: {accuracy:.2f}")

    def comparison(self):
        svm_accuracy = self.results['svm']
        ann_accuracy = self.results['ann']
        print("Comparison of SVM and ANN:")
        print(f"SVM Accuracy: {svm_accuracy:.2f}")
        print(f"ANN Accuracy: {ann_accuracy:.2f}")
        if svm_accuracy > ann_accuracy:
            accuracy = svm_accuracy - ann_accuracy
            print(f"Winner: SVM (by {accuracy:.2f})")
        elif ann_accuracy > svm_accuracy:
            accuracy = ann_accuracy - svm_accuracy
            print(f"Winner: ANN (by {accuracy:.2f})")
        else:
            print("Tie")
def main():
    d_path = "c:/Users/namkh/OneDrive/Documents/UTS 2025-2026/DP and CNN/student_25590807"
    metadata_file_location = "c:/Users/namkh/OneDrive/Documents/UTS 2025-2026/DP and CNN/student_25590807/metadata.json"
    loader = first_load(d_path, metadata_file_location)
    extractor = feature_extract()
    images, labels = loader.loading_images(max_iteration_per_class=50)
    
    table = {}
    best_acc = 0 
    best_model_name = None
    best_predictions = None
    best_true_labels = None
    best_feature_type = None
    
    type_features = ['hog', 'lbp', 'raw']
    for type_feature in type_features:
        features = []
        for image in images:
            if type_feature == 'hog':
                feature = extractor.feature_hog_extract(image)
            elif type_feature == 'lbp':
                feature = extractor.feature_lbp_extract(image)
            elif type_feature == 'raw':
                feature = extractor.feature_raw_extract(image)
            features.append(feature)
        features = np.array(features)
        classifier = classifying()
        classifier.train_svm(features, labels)
        classifier.train_ann(features, labels)
        svm_accuracy = classifier.results['svm']
        ann_accuracy = classifier.results['ann']
        table[type_feature] = {
            'svm': svm_accuracy,
            'ann': ann_accuracy
        }
        if svm_accuracy > best_acc:
            best_acc = svm_accuracy
            best_model_name = f'SVM+{type_feature.upper()}'
            best_feature_type = type_feature
            X_train, X_test, Y_train, Y_test = train_test_split(features, labels, test_size=0.2, random_state=42)
            best_predictions = classifier.svm_model.predict(X_test)
            best_true_labels = Y_test
            
        if ann_accuracy > best_acc:
            best_acc = ann_accuracy
            best_model_name = f'ANN+{type_feature.upper()}'
            best_feature_type = type_feature
            X_train, X_test, Y_train, Y_test = train_test_split(features, labels, test_size=0.2, random_state=42)
            best_predictions = classifier.ann_model.predict(X_test)
            best_true_labels = Y_test
        classifier.comparison()
    
    print(f"{'Classifier/Feature':<20} {'HOG':<8} {'LBP':<8} {'Raw':<8}")
    print("-" * 50)
    print(f"{'SVM':<20} {table['hog']['svm']:<8.2f} {table['lbp']['svm']:<8.2f} {table['raw']['svm']:<8.2f}")
    print(f"{'ANN':<20} {table['hog']['ann']:<8.2f} {table['lbp']['ann']:<8.2f} {table['raw']['ann']:<8.2f}")
    
    print(f"\nBest Result: {best_model_name} with {best_acc:.1%} accuracy")
    
    if best_predictions is not None and len(best_true_labels) > 0:
        cm = confusion_matrix(best_true_labels, best_predictions)
        unique_labels = sorted(list(set(best_true_labels)))
        print(f"{'True/Pred':<10}", end="")
        for label in unique_labels:
            print(f"{label:<8}", end="")
        print()
        for i, true_label in enumerate(unique_labels):
            print(f"{true_label:<10}", end="")
            for j in range(len(unique_labels)):
                print(f"{cm[i,j]:<8}", end="")
            print()
    

if __name__ == "__main__":
    main()
   
