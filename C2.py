import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

# Salary Sufficiency Prediction: Does salary match living cost?

output_file = open('c2_analysis_output.txt', 'w', encoding='utf-8')

def log_output(message=""):
    print(message)
    output_file.write(message + "\n")

# Load cost of living dataset
cost_of_living_df = pd.read_csv(r'C:\Users\prtkt\Desktop\DAV Lab\davinternal\Cost_of_Living_Index_by_Country_2024(in).csv')

log_output("C2: SALARY SUFFICIENCY PREDICTION")

log_output(f"Dataset shape: {cost_of_living_df.shape[0]} countries, {cost_of_living_df.shape[1]} features")
log_output("\nFirst 5 rows:")
log_output(str(cost_of_living_df.head()))

# Generate synthetic salary data based on economic indicators
log_output("STEP 1: GENERATE SYNTHETIC SALARY DATA")

np.random.seed(42)
salaries = []
countries_list = []
cost_indices = []
rent_indices = []
purchasing_power = []

for idx, row in cost_of_living_df.iterrows():
    country = row['Country']
    col_index = row['Cost of Living Index']
    rent_index = row['Rent Index']
    ppp = row['Local Purchasing Power Index']
    
    # Generate 3 salary samples per country with variation
    base_salary = (ppp * 1000) + np.random.normal(0, ppp * 100, 3)
    
    for salary in base_salary:
        salaries.append(max(salary, 10000))
        countries_list.append(country)
        cost_indices.append(col_index)
        rent_indices.append(rent_index)
        purchasing_power.append(ppp)

# Create salary dataset
salary_data = pd.DataFrame({
    'Country': countries_list,
    'Annual_Salary': salaries,
    'Cost_of_Living_Index': cost_indices,
    'Rent_Index': rent_indices,
    'Local_Purchasing_Power': purchasing_power
})

# Calculate salary to cost of living ratio
salary_data['Salary_to_COL_Ratio'] = salary_data['Annual_Salary'] / (salary_data['Cost_of_Living_Index'] * 1000)

def categorize_sufficiency(ratio):
    if ratio >= 1.5:
        return 'Sufficient'
    elif ratio >= 1.0:
        return 'Borderline'
    else:
        return 'Insufficient'

salary_data['Salary_Sufficiency'] = salary_data['Salary_to_COL_Ratio'].apply(categorize_sufficiency)

log_output(f"\nGenerated {len(salary_data)} salary records")
log_output("\nSample data:")
log_output(str(salary_data.head(10)))
log_output("\nSalary Distribution:")
log_output(str(salary_data['Salary_Sufficiency'].value_counts()))

# Prepare data for machine learning
log_output("STEP 2: DATA PREPARATION")

features = ['Annual_Salary', 'Cost_of_Living_Index', 'Rent_Index', 'Local_Purchasing_Power']
X = salary_data[features].values
y = salary_data['Salary_Sufficiency'].values

# Encode labels
label_to_int = {'Insufficient': 0, 'Borderline': 1, 'Sufficient': 2}
int_to_label = {0: 'Insufficient', 1: 'Borderline', 2: 'Sufficient'}
y_encoded = np.array([label_to_int[label] for label in y])

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split (80-20)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

log_output(f"\nFeatures: {features}")
log_output(f"Training samples: {len(X_train)}")
log_output(f"Test samples: {len(X_test)}")

# Train Random Forest classifier
log_output("STEP 3: RANDOM FOREST CLASSIFICATION")

rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)
rf_accuracy = accuracy_score(y_test, y_pred_rf)

log_output(f"\nAccuracy: {rf_accuracy:.4f}")
log_output("\nConfusion Matrix:")
cm_rf = confusion_matrix(y_test, y_pred_rf)
log_output(str(cm_rf))

log_output("\nClassification Report:")
class_names = ['Insufficient', 'Borderline', 'Sufficient']
log_output(str(classification_report(y_test, y_pred_rf, target_names=class_names)))

log_output("\nFeature Importance:")
for i, feature in enumerate(features):
    log_output(f"  {feature}: {rf_model.feature_importances_[i]:.4f}")

# Train SVM classifier
log_output("STEP 4: SUPPORT VECTOR MACHINE (SVM) CLASSIFICATION")

svm_model = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
svm_model.fit(X_train, y_train)
y_pred_svm = svm_model.predict(X_test)
svm_accuracy = accuracy_score(y_test, y_pred_svm)

log_output(f"\nAccuracy: {svm_accuracy:.4f}")
log_output("\nConfusion Matrix:")
cm_svm = confusion_matrix(y_test, y_pred_svm)
log_output(str(cm_svm))

log_output("\nClassification Report:")
log_output(str(classification_report(y_test, y_pred_svm, target_names=class_names)))

# Model comparison
log_output("MODEL COMPARISON")

log_output(f"\nRandom Forest Accuracy: {rf_accuracy:.4f}")
log_output(f"SVM Accuracy:          {svm_accuracy:.4f}")

color_map = {'Insufficient': '#e74c3c', 'Borderline': '#f39c12', 'Sufficient': '#2ecc71'}

# Visualization 1: Main comparison with both models
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('C2: Salary Sufficiency - Random Forest vs SVM Comparison', fontsize=16, fontweight='bold')

ax1 = axes[0, 0]
salary_dist = salary_data['Salary_Sufficiency'].value_counts()
colors = ['#e74c3c', '#f39c12', '#2ecc71']
salary_dist.plot(kind='bar', ax=ax1, color=colors)
ax1.set_title('Salary Sufficiency Distribution')
ax1.set_ylabel('Count')
ax1.set_xlabel('Category')
ax1.tick_params(axis='x', rotation=45)

ax2 = axes[0, 1]
sns.heatmap(cm_rf, annot=True, fmt='d', ax=ax2, cmap='Blues', xticklabels=class_names, yticklabels=class_names)
ax2.set_title('Random Forest Confusion Matrix')
ax2.set_ylabel('True Label')
ax2.set_xlabel('Predicted Label')

ax3 = axes[0, 2]
sns.heatmap(cm_svm, annot=True, fmt='d', ax=ax3, cmap='Oranges', xticklabels=class_names, yticklabels=class_names)
ax3.set_title('SVM Confusion Matrix')
ax3.set_ylabel('True Label')
ax3.set_xlabel('Predicted Label')

ax4 = axes[1, 0]
importance_sorted = sorted(zip(features, rf_model.feature_importances_), key=lambda x: x[1], reverse=True)
feat_names, feat_scores = zip(*importance_sorted)
ax4.barh(feat_names, feat_scores, color='#3498db')
ax4.set_xlabel('Importance Score')
ax4.set_title('Random Forest Feature Importance')
ax4.grid(axis='x', alpha=0.3)

ax5 = axes[1, 1]
models = ['Random Forest', 'SVM']
accuracies = [rf_accuracy, svm_accuracy]
bars = ax5.bar(models, accuracies, color=['#3498db', '#e67e22'])
ax5.set_title('Accuracy Comparison')
ax5.set_ylabel('Accuracy')
ax5.set_ylim([0, 1])
for i, (model, acc) in enumerate(zip(models, accuracies)):
    ax5.text(i, acc + 0.02, f'{acc:.2%}', ha='center', fontweight='bold')

ax6 = axes[1, 2]
agreement_matrix = np.zeros((3, 3))
for i in range(len(y_pred_rf)):
    agreement_matrix[y_pred_rf[i]][y_pred_svm[i]] += 1
sns.heatmap(agreement_matrix, annot=True, fmt='.0f', ax=ax6, cmap='Greens', xticklabels=class_names, yticklabels=class_names)
ax6.set_title('Prediction Agreement (RF vs SVM)')
ax6.set_ylabel('Random Forest')
ax6.set_xlabel('SVM')

plt.tight_layout()
log_output("\nVISUALIZATION 1: Model Comparison (RF vs SVM) displayed")
plt.show()

# Visualization 2: Feature distributions
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Feature Distributions by Category', fontsize=14, fontweight='bold')

for idx, feature in enumerate(features):
    ax = axes[idx // 2, idx % 2]
    
    for category in class_names:
        data = salary_data[salary_data['Salary_Sufficiency'] == category][feature]
        ax.hist(data, alpha=0.6, label=category, bins=15, color=color_map[category])
    
    ax.set_xlabel(feature)
    ax.set_ylabel('Frequency')
    ax.set_title(f'{feature} Distribution')
    ax.legend()
    ax.grid(alpha=0.3)

plt.tight_layout()
log_output("VISUALIZATION 2: Feature Distributions displayed")
plt.show()

# Visualization 3: Feature relationships
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Feature Relationships by Category', fontsize=14, fontweight='bold')

ax = axes[0, 0]
for category in class_names:
    mask = salary_data['Salary_Sufficiency'] == category
    ax.scatter(salary_data[mask]['Cost_of_Living_Index'], 
              salary_data[mask]['Annual_Salary'],
              label=category, alpha=0.6, s=50, color=color_map[category])
ax.set_xlabel('Cost of Living Index')
ax.set_ylabel('Annual Salary')
ax.set_title('Salary vs Cost of Living')
ax.legend()
ax.grid(alpha=0.3)

ax = axes[0, 1]
for category in class_names:
    mask = salary_data['Salary_Sufficiency'] == category
    ax.scatter(salary_data[mask]['Cost_of_Living_Index'],
              salary_data[mask]['Salary_to_COL_Ratio'],
              label=category, alpha=0.6, s=50, color=color_map[category])
ax.set_xlabel('Cost of Living Index')
ax.set_ylabel('Salary to COL Ratio')
ax.set_title('Ratio vs Cost of Living')
ax.legend()
ax.grid(alpha=0.3)

ax = axes[1, 0]
for category in class_names:
    mask = salary_data['Salary_Sufficiency'] == category
    ax.scatter(salary_data[mask]['Rent_Index'],
              salary_data[mask]['Annual_Salary'],
              label=category, alpha=0.6, s=50, color=color_map[category])
ax.set_xlabel('Rent Index')
ax.set_ylabel('Annual Salary')
ax.set_title('Salary vs Rent Index')
ax.legend()
ax.grid(alpha=0.3)

ax = axes[1, 1]
for category in class_names:
    mask = salary_data['Salary_Sufficiency'] == category
    ax.scatter(salary_data[mask]['Local_Purchasing_Power'],
              salary_data[mask]['Annual_Salary'],
              label=category, alpha=0.6, s=50, color=color_map[category])
ax.set_xlabel('Local Purchasing Power')
ax.set_ylabel('Annual Salary')
ax.set_title('Salary vs Purchasing Power')
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
log_output("VISUALIZATION 3: Scatter Plots displayed")
plt.show()

# Visualization 4: Category distribution pie chart
fig, ax = plt.subplots(figsize=(8, 6))

counts = salary_data['Salary_Sufficiency'].value_counts()
colors = ['#e74c3c', '#f39c12', '#2ecc71']
wedges, texts, autotexts = ax.pie(counts.values, labels=counts.index, autopct='%1.1f%%', colors=colors, startangle=90)
ax.set_title('Salary Sufficiency Distribution', fontsize=14, fontweight='bold')

for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')

plt.tight_layout()
log_output("VISUALIZATION 4: Pie Chart displayed")
plt.show()

# Visualization 5: Correlation Matrix
fig, ax = plt.subplots(figsize=(10, 8))

correlation_matrix = salary_data[features].corr()
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0, 
            square=True, ax=ax, cbar_kws={'label': 'Correlation'}, vmin=-1, vmax=1)
ax.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold')

plt.tight_layout()
log_output("VISUALIZATION 5: Correlation Matrix displayed")
plt.show()

# Sample predictions
log_output("SAMPLE PREDICTIONS")

n_samples_to_show = 5
sample_indices = np.random.choice(len(X_test), n_samples_to_show, replace=False)

log_output(f"\n{'Index':<6} {'Salary':>10} {'COL Index':>10} {'Actual':>12} {'RF Pred':>12} {'SVM Pred':>12} {'RF OK':>6} {'SVM OK':>6}")
log_output("-" * 80)

for idx in sample_indices:
    actual_label = int_to_label[y_test[idx]]
    rf_pred_label = int_to_label[y_pred_rf[idx]]
    svm_pred_label = int_to_label[y_pred_svm[idx]]
    rf_correct = "OK" if actual_label == rf_pred_label else "NO"
    svm_correct = "OK" if actual_label == svm_pred_label else "NO"
    
    salary_val = X_test[idx][0] * scaler.scale_[0] + scaler.mean_[0]
    col_val = X_test[idx][1] * scaler.scale_[1] + scaler.mean_[1]
    
    log_output(f"{idx:<6} ${salary_val:>9.0f} {col_val:>10.1f} {actual_label:>12} {rf_pred_label:>12} {svm_pred_label:>12} {rf_correct:>6} {svm_correct:>6}")

# Summary and insights
log_output("SUMMARY & INSIGHTS")

sufficient_count = (salary_data['Salary_Sufficiency'] == 'Sufficient').sum()
borderline_count = (salary_data['Salary_Sufficiency'] == 'Borderline').sum()
insufficient_count = (salary_data['Salary_Sufficiency'] == 'Insufficient').sum()

importance_sorted = sorted(zip(features, rf_model.feature_importances_), key=lambda x: x[1], reverse=True)

# Calculate agreement/disagreement between models
agreement_count = np.sum(y_pred_rf == y_pred_svm)
disagreement_count = len(y_pred_rf) - agreement_count

summary_text = f"""
Dataset Overview:
  Total samples: {len(salary_data)}
  Countries: {len(cost_of_living_df)}
  Features: {', '.join(features)}

RANDOM FOREST CLASSIFIER:
  Trees: 100 | Max Depth: 10
  Test Accuracy: {rf_accuracy:.4f}
  Strengths: Captures non-linear patterns, feature importance
  
SVM CLASSIFIER:
  Kernel: RBF
  Test Accuracy: {svm_accuracy:.4f}
  Strengths: Margin-based classification, effective scaling

Model Agreement:
  Agree on predictions: {agreement_count} ({agreement_count/len(y_pred_rf)*100:.1f}%)
  Disagree on predictions: {disagreement_count} ({disagreement_count/len(y_pred_rf)*100:.1f}%)

Salary Sufficiency Breakdown:
  Sufficient: {sufficient_count} ({sufficient_count/len(salary_data)*100:.1f}%)
  Borderline: {borderline_count} ({borderline_count/len(salary_data)*100:.1f}%)
  Insufficient: {insufficient_count} ({insufficient_count/len(salary_data)*100:.1f}%)

Top 3 Important Features (Random Forest):
"""

for i, (feat, score) in enumerate(importance_sorted[:3], 1):
    summary_text += f"\n  {i}. {feat}: {score:.4f}"

summary_text += f"""

Recommended Model: {'Random Forest' if rf_accuracy > svm_accuracy else 'SVM'} ({max(rf_accuracy, svm_accuracy):.4f} accuracy)

Random Forest Advantages:
  - Non-linear relationship modeling
  - Feature importance rankings
  - Robust to outliers

SVM Advantages:
  - Effective margin-based classification
  - Works well with scaled features
  - Less overfitting risk

Visualizations Created (5 types):
  1. Model Comparison (Both Confusion Matrices, Accuracy, Feature Importance, Agreement)
  2. Feature Distributions (Histograms)
  3. Feature Relationships (Scatter Plots)
  4. Category Distribution (Pie Chart)
  5. Feature Correlation Matrix
"""

log_output(summary_text)
output_file.close()
print("\nOutput saved to 'c2_analysis_output.txt'")
print("5 visualization windows displayed!")
