import numpy as np
import pandas as pd
from collections import Counter
import math

# Define categorical and continuous columns based on our analysis
CATEGORICAL_COLS = [0, 3, 4, 5, 6, 8, 9, 11, 12]
CONTINUOUS_COLS = [1, 2, 7, 10, 13, 14]
CLASS_COL = 15  # Last column is the class label

def load_data(file_path):
    """Load data from file and return as a list of lists"""
    with open(file_path, 'r') as f:
        data = [line.strip().split(',') for line in f]
    return data

def handle_missing_values(train_data, test_data):
    """
    Replace missing values with median for continuous attributes
    and median (alphabetically sorted) for categorical attributes
    """
    n_cols = len(train_data[0])
    medians = {}
    
    # Calculate medians from training data
    for col in range(n_cols - 1):  # Exclude class label column
        values = [row[col] for row in train_data if row[col] != '?']
        
        if col in CONTINUOUS_COLS:
            # Convert to float for continuous columns
            numeric_values = [float(val) for val in values]
            medians[col] = np.median(numeric_values)
        else:
            # For categorical, sort alphabetically and take the middle value
            sorted_values = sorted(values)
            medians[col] = sorted_values[len(sorted_values) // 2]
    
    # Replace missing values in training data
    for row in train_data:
        for col in range(n_cols - 1):
            if row[col] == '?':
                row[col] = str(medians[col])
    
    # Replace missing values in test data
    for row in test_data:
        for col in range(n_cols - 1):
            if row[col] == '?':
                row[col] = str(medians[col])
    
    return train_data, test_data, medians

def convert_types(data):
    """Convert data types to appropriate numeric or string types"""
    for row in data:
        for i in range(len(row)):
            if i in CONTINUOUS_COLS:
                row[i] = float(row[i])
    return data

class Node:
    """Node class for decision tree"""
    def __init__(self, is_leaf=False, label=None, feature_idx=None, threshold=None, 
                 categorical_split=None, children=None):
        self.is_leaf = is_leaf
        self.label = label  # Class label if this is a leaf node
        self.feature_idx = feature_idx  # Feature index to split on
        self.threshold = threshold  # Threshold for continuous features
        self.categorical_split = categorical_split  # Dict mapping categorical values to child indices
        self.children = children or []  # Child nodes
    
    def __str__(self, level=0):
        """String representation of the node for printing the tree"""
        indent = "  " * level
        if self.is_leaf:
            return f"{indent}Leaf: Class={self.label}"
        
        if self.threshold is not None:
            # Continuous feature split
            result = f"{indent}Feature {self.feature_idx} <= {self.threshold}?\n"
            result += self.children[0].__str__(level + 1) + "\n"
            result += f"{indent}Feature {self.feature_idx} > {self.threshold}?\n"
            result += self.children[1].__str__(level + 1)
            return result
        else:
            # Categorical feature split
            result = f"{indent}Feature {self.feature_idx} split:\n"
            for value, child_idx in self.categorical_split.items():
                result += f"{indent}  Value={value}:\n"
                result += self.children[child_idx].__str__(level + 2)
                if child_idx < len(self.children) - 1:
                    result += "\n"
            return result

class DecisionTree:
    """Base class for decision tree algorithm"""
    def __init__(self, max_depth=None, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None
    
    def fit(self, X, y):
        """Build the decision tree"""
        self.root = self._grow_tree(X, y)
        return self
    
    def predict(self, X):
        """Predict class labels for samples in X"""
        return [self._predict_sample(sample, self.root) for sample in X]
    
    def _predict_sample(self, sample, node):
        """Predict class label for a single sample"""
        if node.is_leaf:
            return node.label
        
        feature_value = sample[node.feature_idx]
        
        if node.threshold is not None:
            # Continuous feature
            if feature_value <= node.threshold:
                return self._predict_sample(sample, node.children[0])
            else:
                return self._predict_sample(sample, node.children[1])
        else:
            # Categorical feature
            if feature_value in node.categorical_split:
                child_idx = node.categorical_split[feature_value]
                return self._predict_sample(sample, node.children[child_idx])
            else:
                # Handle unseen categorical value
                # Return the most common class label from children
                class_counts = {}
                for child in node.children:
                    if child.is_leaf:
                        class_counts[child.label] = class_counts.get(child.label, 0) + 1
                
                if class_counts:
                    return max(class_counts.items(), key=lambda x: x[1])[0]
                else:
                    # If no leaf children, return the label of the first child
                    return self._predict_sample(sample, node.children[0])
    
    def _grow_tree(self, X, y, depth=0):
        """Recursively grow the decision tree"""
        n_samples = len(X)
        n_features = len(X[0]) if n_samples > 0 else 0
        n_classes = len(set(y)) if y else 0
        
        # Check stopping criteria
        if (self.max_depth is not None and depth >= self.max_depth) or \
           n_samples < self.min_samples_split or \
           n_classes <= 1:
            leaf_label = self._most_common_label(y)
            return Node(is_leaf=True, label=leaf_label)
        
        # Find the best split
        best_split = self._find_best_split(X, y)
        
        if best_split is None:
            # No good split found
            leaf_label = self._most_common_label(y)
            return Node(is_leaf=True, label=leaf_label)
        
        feature_idx, threshold, categorical_split = best_split
        
        # Split the data
        if threshold is not None:
            # Continuous feature
            left_indices = [i for i in range(n_samples) if X[i][feature_idx] <= threshold]
            right_indices = [i for i in range(n_samples) if X[i][feature_idx] > threshold]
            
            # Skip split if one side is empty
            if not left_indices or not right_indices:
                leaf_label = self._most_common_label(y)
                return Node(is_leaf=True, label=leaf_label)
            
            # Create child nodes
            left_X = [X[i] for i in left_indices]
            left_y = [y[i] for i in left_indices]
            right_X = [X[i] for i in right_indices]
            right_y = [y[i] for i in right_indices]
            
            left_subtree = self._grow_tree(left_X, left_y, depth + 1)
            right_subtree = self._grow_tree(right_X, right_y, depth + 1)
            
            return Node(
                feature_idx=feature_idx,
                threshold=threshold,
                children=[left_subtree, right_subtree]
            )
        else:
            # Categorical feature
            # Group data by categorical values
            value_indices = {}
            for i in range(n_samples):
                value = X[i][feature_idx]
                if value not in value_indices:
                    value_indices[value] = []
                value_indices[value].append(i)
            
            # Check if split is possible
            if len(value_indices) <= 1:
                leaf_label = self._most_common_label(y)
                return Node(is_leaf=True, label=leaf_label)
            
            # Create child nodes for each categorical value
            children = []
            value_to_child = {}
            
            for idx, (value, indices) in enumerate(value_indices.items()):
                child_X = [X[i] for i in indices]
                child_y = [y[i] for i in indices]
                child_node = self._grow_tree(child_X, child_y, depth + 1)
                children.append(child_node)
                value_to_child[value] = idx
            
            return Node(
                feature_idx=feature_idx,
                categorical_split=value_to_child,
                children=children
            )
    
    def _most_common_label(self, y):
        """Return the most common class label"""
        if not y:
            return "+"  # Default to positive class if no examples
        counter = Counter(y)
        return counter.most_common(1)[0][0]
    
    def _find_best_split(self, X, y):
        """Find the best feature and threshold for splitting the data"""
        # This method will be implemented by the derived classes
        raise NotImplementedError

class C45(DecisionTree):
    """C4.5 decision tree algorithm"""
    
    def _find_best_split(self, X, y):
        """Find the best split using information gain ratio"""
        n_samples = len(X)
        if n_samples == 0:
            return None
            
        n_features = len(X[0])
        
        # Calculate entropy of the current node
        current_entropy = self._entropy(y)
        if current_entropy == 0:
            return None  # All samples belong to the same class
        
        best_gain_ratio = -float('inf')
        best_split = None
        
        # Try all features
        for feature_idx in range(n_features):
            if feature_idx in CATEGORICAL_COLS:
                # Categorical feature
                # Calculate information gain
                values = set(X[i][feature_idx] for i in range(n_samples))
                value_counts = {value: 0 for value in values}
                value_labels = {value: [] for value in values}
                
                for i in range(n_samples):
                    value = X[i][feature_idx]
                    value_counts[value] += 1
                    value_labels[value].append(y[i])
                
                # Calculate weighted entropy
                weighted_entropy = sum(
                    (value_counts[value] / n_samples) * self._entropy(value_labels[value])
                    for value in values
                )
                
                # Calculate information gain
                info_gain = current_entropy - weighted_entropy
                
                # Calculate split information (avoid division by zero)
                split_info = -sum(
                    (value_counts[value] / n_samples) * 
                    (math.log2(value_counts[value] / n_samples) if value_counts[value] > 0 else 0)
                    for value in values
                )
                
                # Calculate gain ratio (avoid division by zero)
                gain_ratio = info_gain / split_info if split_info > 0 else 0
                
                if gain_ratio > best_gain_ratio:
                    best_gain_ratio = gain_ratio
                    best_split = (feature_idx, None, {value: i for i, value in enumerate(values)})
            
            elif feature_idx in CONTINUOUS_COLS:
                # Continuous feature
                # Sort values
                sorted_indices = sorted(range(n_samples), key=lambda i: X[i][feature_idx])
                sorted_values = [X[sorted_indices[i]][feature_idx] for i in range(n_samples)]
                sorted_labels = [y[sorted_indices[i]] for i in range(n_samples)]
                
                # Try all possible thresholds
                for i in range(1, n_samples):
                    # Only consider thresholds between different values
                    if sorted_values[i] > sorted_values[i-1]:
                        threshold = (sorted_values[i] + sorted_values[i-1]) / 2
                        
                        # Split by threshold
                        left_labels = sorted_labels[:i]
                        right_labels = sorted_labels[i:]
                        
                        # Calculate weighted entropy
                        left_weight = i / n_samples
                        right_weight = (n_samples - i) / n_samples
                        weighted_entropy = (
                            left_weight * self._entropy(left_labels) +
                            right_weight * self._entropy(right_labels)
                        )
                        
                        # Calculate information gain
                        info_gain = current_entropy - weighted_entropy
                        
                        # Calculate split information (avoid division by zero)
                        split_info = -(
                            left_weight * math.log2(left_weight) if left_weight > 0 else 0 +
                            right_weight * math.log2(right_weight) if right_weight > 0 else 0
                        )
                        
                        # Calculate gain ratio (avoid division by zero)
                        gain_ratio = info_gain / split_info if split_info > 0 else 0
                        
                        if gain_ratio > best_gain_ratio:
                            best_gain_ratio = gain_ratio
                            best_split = (feature_idx, threshold, None)
        
        return best_split
    
    def _entropy(self, y):
        """Calculate entropy of a set of labels"""
        n_samples = len(y)
        if n_samples == 0:
            return 0
        
        class_counts = Counter(y)
        entropy = -sum(
            (count / n_samples) * math.log2(count / n_samples)
            for count in class_counts.values()
        )
        
        return entropy

class CART(DecisionTree):
    """CART decision tree algorithm"""
    
    def _find_best_split(self, X, y):
        """Find the best split using Gini index"""
        n_samples = len(X)
        if n_samples == 0:
            return None
            
        n_features = len(X[0]) if n_samples > 0 else 0
        
        # Calculate Gini index of the current node
        current_gini = self._gini(y)
        if current_gini == 0:
            return None  # All samples belong to the same class
        
        best_gini_gain = -float('inf')
        best_split = None
        
        # Try all features
        for feature_idx in range(n_features):
            if feature_idx in CATEGORICAL_COLS:
                # Categorical feature
                # Calculate Gini gain
                values = set(X[i][feature_idx] for i in range(n_samples))
                value_counts = {value: 0 for value in values}
                value_labels = {value: [] for value in values}
                
                for i in range(n_samples):
                    value = X[i][feature_idx]
                    value_counts[value] += 1
                    value_labels[value].append(y[i])
                
                # Calculate weighted Gini
                weighted_gini = sum(
                    (value_counts[value] / n_samples) * self._gini(value_labels[value])
                    for value in values
                )
                
                # Calculate Gini gain
                gini_gain = current_gini - weighted_gini
                
                if gini_gain > best_gini_gain:
                    best_gini_gain = gini_gain
                    best_split = (feature_idx, None, {value: i for i, value in enumerate(values)})
            
            elif feature_idx in CONTINUOUS_COLS:
                # Continuous feature
                # Sort values
                sorted_indices = sorted(range(n_samples), key=lambda i: X[i][feature_idx])
                sorted_values = [X[sorted_indices[i]][feature_idx] for i in range(n_samples)]
                sorted_labels = [y[sorted_indices[i]] for i in range(n_samples)]
                
                # Try all possible thresholds
                for i in range(1, n_samples):
                    # Only consider thresholds between different values
                    if sorted_values[i] > sorted_values[i-1]:
                        threshold = (sorted_values[i] + sorted_values[i-1]) / 2
                        
                        # Split by threshold
                        left_labels = sorted_labels[:i]
                        right_labels = sorted_labels[i:]
                        
                        # Calculate weighted Gini
                        left_weight = i / n_samples
                        right_weight = (n_samples - i) / n_samples
                        weighted_gini = (
                            left_weight * self._gini(left_labels) +
                            right_weight * self._gini(right_labels)
                        )
                        
                        # Calculate Gini gain
                        gini_gain = current_gini - weighted_gini
                        
                        if gini_gain > best_gini_gain:
                            best_gini_gain = gini_gain
                            best_split = (feature_idx, threshold, None)
        
        return best_split
    
    def _gini(self, y):
        """Calculate Gini index of a set of labels"""
        n_samples = len(y)
        if n_samples == 0:
            return 0
        
        class_counts = Counter(y)
        gini = 1 - sum(
            (count / n_samples) ** 2
            for count in class_counts.values()
        )
        
        return gini

def calc_f1_score(y_true, y_pred):
    """Calculate F1 score"""
    # Count true positives, false positives, and false negatives
    tp = sum(1 for true, pred in zip(y_true, y_pred) if true == '+' and pred == '+')
    fp = sum(1 for true, pred in zip(y_true, y_pred) if true == '-' and pred == '+')
    fn = sum(1 for true, pred in zip(y_true, y_pred) if true == '+' and pred == '-')
    
    # Calculate precision and recall
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    
    # Calculate F1 score
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return f1

def cross_validation(model_class, X, y, n_folds=10, **model_params):
    """Perform k-fold cross-validation"""
    # Split data into n_folds
    fold_size = len(X) // n_folds
    f1_scores = []
    
    for i in range(n_folds):
        # Split data into training and validation sets
        val_start_idx = i * fold_size
        val_end_idx = (i + 1) * fold_size if i < n_folds - 1 else len(X)
        
        val_X = X[val_start_idx:val_end_idx]
        val_y = y[val_start_idx:val_end_idx]
        
        train_X = X[:val_start_idx] + X[val_end_idx:]
        train_y = y[:val_start_idx] + y[val_end_idx:]
        
        # Train model
        model = model_class(**model_params)
        model.fit(train_X, train_y)
        
        # Make predictions
        val_pred = model.predict(val_X)
        
        # Calculate F1 score
        f1 = calc_f1_score(val_y, val_pred)
        f1_scores.append(f1)
    
    return f1_scores, sum(f1_scores) / len(f1_scores)

def main():
    # Load data
    train_data = load_data('training.data')
    test_data = load_data('test.data')
    
    # Handle missing values
    train_data, test_data, medians = handle_missing_values(train_data, test_data)
    
    # Convert to appropriate types
    train_data = convert_types(train_data)
    test_data = convert_types(test_data)
    
    # Extract features and labels
    X_train = [row[:-1] for row in train_data]
    y_train = [row[-1] for row in train_data]
    X_test = [row[:-1] for row in test_data]
    y_test = [row[-1] for row in test_data]
    
    # Define hyperparameters to try
    # Reduced to speed up execution
    max_depths = [None, 10, 20]
    min_samples_splits = [2, 5]
    
    print("Starting 10-fold cross-validation for C4.5...")
    
    # Cross-validation for C4.5
    best_c45_params = None
    best_c45_avg_f1 = -float('inf')
    
    for max_depth in max_depths:
        for min_samples_split in min_samples_splits:
            print(f"C4.5 with max_depth={max_depth}, min_samples_split={min_samples_split}")
            f1_scores, avg_f1 = cross_validation(
                C45, X_train, y_train, 
                n_folds=10, 
                max_depth=max_depth, 
                min_samples_split=min_samples_split
            )
            
            print(f"  Fold F1 scores: {f1_scores}")
            print(f"  Average F1 score: {avg_f1:.4f}")
            
            if avg_f1 > best_c45_avg_f1:
                best_c45_avg_f1 = avg_f1
                best_c45_params = {
                    'max_depth': max_depth,
                    'min_samples_split': min_samples_split
                }
    
    print(f"\nBest C4.5 parameters: {best_c45_params}")
    print(f"Best C4.5 average F1 score: {best_c45_avg_f1:.4f}")
    
    # Train final C4.5 model with best parameters
    best_c45 = C45(**best_c45_params)
    best_c45.fit(X_train, y_train)
    
    # Evaluate on test set
    c45_test_pred = best_c45.predict(X_test)
    c45_test_f1 = calc_f1_score(y_test, c45_test_pred)
    
    print(f"C4.5 F1 score on test set: {c45_test_f1:.4f}")
    
    print("\nStarting 10-fold cross-validation for CART...")
    
    # Cross-validation for CART
    best_cart_params = None
    best_cart_avg_f1 = -float('inf')
    
    for max_depth in max_depths:
        for min_samples_split in min_samples_splits:
            print(f"CART with max_depth={max_depth}, min_samples_split={min_samples_split}")
            f1_scores, avg_f1 = cross_validation(
                CART, X_train, y_train, 
                n_folds=10, 
                max_depth=max_depth, 
                min_samples_split=min_samples_split
            )
            
            print(f"  Fold F1 scores: {f1_scores}")
            print(f"  Average F1 score: {avg_f1:.4f}")
            
            if avg_f1 > best_cart_avg_f1:
                best_cart_avg_f1 = avg_f1
                best_cart_params = {
                    'max_depth': max_depth,
                    'min_samples_split': min_samples_split
                }
    
    print(f"\nBest CART parameters: {best_cart_params}")
    print(f"Best CART average F1 score: {best_cart_avg_f1:.4f}")
    
    # Train final CART model with best parameters
    best_cart = CART(**best_cart_params)
    best_cart.fit(X_train, y_train)
    
    # Evaluate on test set
    cart_test_pred = best_cart.predict(X_test)
    cart_test_f1 = calc_f1_score(y_test, cart_test_pred)
    
    print(f"CART F1 score on test set: {cart_test_f1:.4f}")
    
    # Compare C4.5 and CART
    print("\nComparison of C4.5 and CART on test set:")
    print(f"C4.5 F1 score: {c45_test_f1:.4f}")
    print(f"CART F1 score: {cart_test_f1:.4f}")
    
    if c45_test_f1 > cart_test_f1:
        print("C4.5 performed better on this dataset.")
    elif cart_test_f1 > c45_test_f1:
        print("CART performed better on this dataset.")
    else:
        print("Both algorithms performed equally on this dataset.")

if __name__ == "__main__":
    main()