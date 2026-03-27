from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt


def evaluate_model(model, X, y, label_encoder):
    y_pred = model.predict(X)

    print("Accuracy:", accuracy_score(y, y_pred))
    print("\nClassification Report")
    print(classification_report(y, y_pred))

    cm = confusion_matrix(y, y_pred)

    disp = ConfusionMatrixDisplay(cm, display_labels=label_encoder.classes_)
    disp.plot()

    plt.show()
