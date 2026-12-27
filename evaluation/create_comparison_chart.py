import pandas as pd
import matplotlib.pyplot as plt

# Load model comparison results
df = pd.read_csv("evaluation/model_comparison.csv")

# Select metrics
metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]

# Create chart
df.set_index("Model")[metrics].plot(
    kind="bar",
    figsize=(9, 5),
    ylim=(0, 1.1)
)

plt.title("Machine Learning Model Comparison")
plt.xlabel("Models")
plt.ylabel("Score")
plt.xticks(rotation=0)
plt.legend(title="Evaluation Metrics")
plt.tight_layout()

# Save chart
plt.savefig("evaluation/model_comparison.png")
plt.show()

print("Model comparison chart created successfully!")
