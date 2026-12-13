"""Independent Module 2: Decision Tree Gesture Classifier."""

from sklearn.tree import DecisionTreeClassifier
from src.models.base_evaluator import BaseGestureModelModule


class DecisionTreeModelModule(BaseGestureModelModule):
    model_key = "dt"
    model_display_name = "Decision Tree (CART, depth=10, leaf>=10)"

    def build_estimator(self):
        return DecisionTreeClassifier(
            criterion="gini",
            max_depth=10,
            min_samples_leaf=10,
            min_samples_split=20,
            random_state=42,
        )


if __name__ == "__main__":
    module = DecisionTreeModelModule()
    module.train_and_evaluate()
