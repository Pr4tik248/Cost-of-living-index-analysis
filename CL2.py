import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_function, confusion_matrix, classification_report, roc_curve, auc, roc_auc_score)
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.switch_backend('Agg')  # Use non-interactive backend to avoid tkinter issues

# ============================================================================
# STEP 1: LOAD AND PREPARE DATA
# ============================================================================
print("=" * 90)
print("CLASSIFICATION: Product Demand Pattern Discovery Across Countries")
print("=" * 90)

df = pd.read_csv(r"C:\Users\prtkt\Desktop\DAV Lab\davinternal\Cost_of_Living_Index_by_Country_2024(in).csv")
print(f"\nDataset loaded: {df.shape[0]} countries, {df.shape[1]} features")
print("\nFirst 5 rows:")
print(df.head())

# ============================================================================
# STEP 2: CREATE TARGET LABELS (Classification Labels)
# ============================================================================
print("\n" + "=" * 90)
print("STEP 1: CREATE CLASSIFICATION LABELS")
print("=" * 90)

# Create classification target based on Cost of Living Index
# Using quantile-based approach to create balanced classes
quantiles = df['Cost of Living Index'].quantile([0.33, 0.67])
print(f"\nQuantiles for stratification:")
print(f"  33rd percentile: {quantiles[0.33]:.2f}")
print(f"  67th percentile: {quantiles[0.67]:.2f}")

def classify_demand_level(cost_index):
    """
    Classify countries into demand categories:
    - 0: Low-Cost Market (Lower Demand, Price Sensitive)
    - 1: Medium-Cost Market (Balanced Demand)
    - 2: High-Cost Market (Premium Demand, High Purchasing Power)
    """
    if cost_index < quantiles[0.33]:
        return 0  # Low-Cost
    elif cost_index < quantiles[0.67]:
        return 1  # Medium-Cost
    else:
        return 2  # High-Cost

df['Demand_Category'] = df['Cost of Living Index'].apply(classify_demand_level)

# Label mapping for interpretability
demand_labels = {0: 'Low-Cost Market', 1: 'Medium-Cost Market', 2: 'High-Cost Market'}

print("\nClass Distribution:")
print(df['Demand_Category'].value_counts().sort_index())
for cat_id in sorted(df['Demand_Category'].unique()):
    count = (df['Demand_Category'] == cat_id).sum()
    pct = (count / len(df)) * 100
    print(f"  {demand_labels[cat_id]}: {count} countries ({pct:.1f}%)")

# ============================================================================
# STEP 3: SELECT FEATURES AND PREPARE DATA
# ============================================================================
print("\n" + "=" * 90)
print("STEP 2: FEATURE ENGINEERING & DATA PREPARATION")
print("=" * 90)

# Features for classification
feature_cols = ['Cost of Living Index', 'Rent Index', 'Groceries Index', 
                'Restaurant Price Index', 'Local Purchasing Power Index']

X = df[feature_cols].copy()
y = df['Demand_Category'].copy()

print(f"\nFeatures selected: {feature_cols}")
print(f"Feature matrix shape: {X.shape}")

# Handle any missing values
print(f"\nMissing values: {X.isnull().sum().sum()}")
X = X.fillna(X.mean())

# Feature scaling
print("\nStandardizing features (mean=0, std=1)...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"Scaled data shape: {X_scaled.shape}")
print(f"Scaled mean: {X_scaled.mean(axis=0).round(3)}")
print(f"Scaled std: {X_scaled.std(axis=0).round(3)}")

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTrain-Test Split:")
print(f"  Training set: {X_train.shape[0]} samples")
print(f"  Testing set: {X_test.shape[0]} samples")

# ============================================================================
# APPROACH 1: LOGISTIC REGRESSION (Linear Classification)
# ============================================================================
print("\n" + "=" * 90)
print("APPROACH 1: LOGISTIC REGRESSION (Linear Classification)")
print("=" * 90)
print("\nWhy Logistic Regression?")
print("  • Interpretable and efficient for multi-class classification")
print("  • Provides probability scores for class predictions")
print("  • Good baseline for understanding feature importance")

# Train Logistic Regression
print("\nTraining Logistic Regression...")
lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train, y_train)

# Predictions
y_pred_lr = lr_model.predict(X_test)
y_pred_proba_lr = lr_model.predict_proba(X_test)

# Evaluate on training and test sets
lr_train_acc = lr_model.score(X_train, y_train)
lr_test_acc = accuracy_score(y_test, y_pred_lr)

print(f"✓ Model trained successfully")
print(f"\nLogistic Regression Performance:")
print(f"  Training Accuracy: {lr_train_acc:.4f}")
print(f"  Testing Accuracy: {lr_test_acc:.4f}")

# Cross-validation
cv_scores_lr = cross_val_score(lr_model, X_scaled, y, cv=5)
print(f"  Cross-Validation Scores: {cv_scores_lr.round(3)}")
print(f"  CV Mean: {cv_scores_lr.mean():.4f} (+/- {cv_scores_lr.std():.4f})")

# Detailed Classification Report
print(f"\nClassification Report - Logistic Regression:")
print(classification_report(y_test, y_pred_lr, target_names=[demand_labels[i] for i in range(3)]))

# Confusion Matrix
cm_lr = confusion_matrix(y_test, y_pred_lr)
print(f"\nConfusion Matrix - Logistic Regression:")
print(cm_lr)

# Feature Coefficients (Importance)
print(f"\nFeature Coefficients (Class Prediction Impact):")
for i, feature in enumerate(feature_cols):
    print(f"  {feature}: {lr_model.coef_[0][i]:.4f}")

# ============================================================================
# APPROACH 2: RANDOM FOREST (Non-Linear Classification)
# ============================================================================
print("\n" + "=" * 90)
print("APPROACH 2: RANDOM FOREST (Non-Linear Classification)")
print("=" * 90)
print("\nWhy Random Forest?")
print("  • Captures non-linear relationships in demand patterns")
print("  • Handles feature interactions automatically")
print("  • Provides robust feature importance rankings")

# Train Random Forest
print("\nTraining Random Forest Classifier...")
rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, 
                                  random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)

# Predictions
y_pred_rf = rf_model.predict(X_test)
y_pred_proba_rf = rf_model.predict_proba(X_test)

# Evaluate on training and test sets
rf_train_acc = rf_model.score(X_train, y_train)
rf_test_acc = accuracy_score(y_test, y_pred_rf)

print(f"✓ Model trained successfully")
print(f"\nRandom Forest Performance:")
print(f"  Training Accuracy: {rf_train_acc:.4f}")
print(f"  Testing Accuracy: {rf_test_acc:.4f}")

# Cross-validation
cv_scores_rf = cross_val_score(rf_model, X_scaled, y, cv=5)
print(f"  Cross-Validation Scores: {cv_scores_rf.round(3)}")
print(f"  CV Mean: {cv_scores_rf.mean():.4f} (+/- {cv_scores_rf.std():.4f})")

# Detailed Classification Report
print(f"\nClassification Report - Random Forest:")
print(classification_report(y_test, y_pred_rf, 
                          target_names=[demand_labels[i] for i in range(3)]))

# Confusion Matrix
cm_rf = confusion_matrix(y_test, y_pred_rf)
print(f"\nConfusion Matrix - Random Forest:")
print(cm_rf)

# Feature Importance
print(f"\nFeature Importance - Random Forest:")
feature_importance_rf = pd.DataFrame({
    'Feature': feature_cols,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

for idx, row in feature_importance_rf.iterrows():
    print(f"  {row['Feature']}: {row['Importance']:.4f}")

# ============================================================================
# EVALUATION METRICS COMPARISON
# ============================================================================
print("\n" + "=" * 90)
print("EVALUATION METRICS COMPARISON")
print("=" * 90)

metrics_comparison = pd.DataFrame({
    'Metric': ['Train Accuracy', 'Test Accuracy', 'CV Mean', 'Precision (macro)', 
               'Recall (macro)', 'F1-Score (macro)'],
    'Logistic Regression': [
        lr_train_acc,
        lr_test_acc,
        cv_scores_lr.mean(),
        precision_score(y_test, y_pred_lr, average='macro'),
        recall_score(y_test, y_pred_lr, average='macro'),
        f1_function(y_test, y_pred_lr, average='macro')
    ],
    'Random Forest': [
        rf_train_acc,
        rf_test_acc,
        cv_scores_rf.mean(),
        precision_score(y_test, y_pred_rf, average='macro'),
        recall_score(y_test, y_pred_rf, average='macro'),
        f1_function(y_test, y_pred_rf, average='macro')
    ]
})

print("\n" + metrics_comparison.to_string(index=False))

# ============================================================================
# PREDICTIONS ON TEST SET
# ============================================================================
print("\n" + "=" * 90)
print("SAMPLE PREDICTIONS ON TEST SET (First 15 samples)")
print("=" * 90)

test_countries = df.iloc[X_test.index if hasattr(X_test, 'index') else np.where(y_test.index)[0]]
predictions_df = pd.DataFrame({
    'Country': test_countries['Country'].values[:15],
    'True_Category': [demand_labels[y] for y in y_test.values[:15]],
    'LR_Prediction': [demand_labels[y] for y in y_pred_lr[:15]],
    'RF_Prediction': [demand_labels[y] for y in y_pred_rf[:15]],
    'LR_Confidence': y_pred_proba_lr[:15].max(axis=1),
    'RF_Confidence': y_pred_proba_rf[:15].max(axis=1)
})

print("\n" + predictions_df.to_string(index=False))

# ============================================================================
# ADVANCED VISUALIZATIONS
# ============================================================================
print("\n" + "=" * 90)
print("GENERATING ADVANCED VISUALIZATIONS")
print("=" * 90)

# ============ VISUALIZATION 1: Confusion Matrices and Feature Importance ============
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Classification Model Comparison: Logistic Regression vs Random Forest', 
             fontsize=14, fontweight='bold')

# Confusion Matrix - Logistic Regression
ax = axes[0, 0]
disp_lr = ConfusionMatrixDisplay(confusion_matrix=cm_lr, 
                                  display_labels=[demand_labels[i] for i in range(3)])
disp_lr.plot(ax=ax, cmap='Blues', values_format='d')
ax.set_title('Confusion Matrix - Logistic Regression')
ax.set_xlabel('Predicted')
ax.set_ylabel('True')

# Confusion Matrix - Random Forest
ax = axes[0, 1]
disp_rf = ConfusionMatrixDisplay(confusion_matrix=cm_rf, 
                                  display_labels=[demand_labels[i] for i in range(3)])
disp_rf.plot(ax=ax, cmap='Greens', values_format='d')
ax.set_title('Confusion Matrix - Random Forest')
ax.set_xlabel('Predicted')
ax.set_ylabel('True')

# Feature Importance - Logistic Regression Coefficients
ax = axes[1, 0]
coef_data = pd.DataFrame({
    'Feature': feature_cols,
    'Coefficient': np.abs(lr_model.coef_[0])
}).sort_values('Coefficient', ascending=True)

ax.barh(coef_data['Feature'], coef_data['Coefficient'], color='steelblue')
ax.set_xlabel('Absolute Coefficient Value')
ax.set_title('Feature Importance - Logistic Regression')
ax.grid(axis='x', alpha=0.3)

# Feature Importance - Random Forest
ax = axes[1, 1]
ax.barh(feature_importance_rf['Feature'], feature_importance_rf['Importance'], color='forestgreen')
ax.set_xlabel('Importance Score')
ax.set_title('Feature Importance - Random Forest')
ax.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig(r'C:\Users\prtkt\Desktop\DAV Lab\1_confusion_matrices_features.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 1_confusion_matrices_features.png")
plt.show()

# ============ VISUALIZATION 2: Model Performance Metrics ============
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Training vs Testing Accuracy
ax = axes[0]
models = ['Logistic Regression', 'Random Forest']
train_accs = [lr_train_acc, rf_train_acc]
test_accs = [lr_test_acc, rf_test_acc]

x = np.arange(len(models))
width = 0.35

bars1 = ax.bar(x - width/2, train_accs, width, label='Train Accuracy', color='skyblue', edgecolor='black')
bars2 = ax.bar(x + width/2, test_accs, width, label='Test Accuracy', color='salmon', edgecolor='black')

ax.set_ylabel('Accuracy', fontsize=11, fontweight='bold')
ax.set_title('Training vs Testing Accuracy', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.legend()
ax.grid(axis='y', alpha=0.3)
ax.set_ylim([0.5, 1.0])

# Add value labels on bars
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

# Cross-Validation Scores
ax = axes[1]
ax.plot(range(1, 6), cv_scores_lr, 'o-', linewidth=2.5, markersize=10, label='Logistic Regression', color='steelblue')
ax.plot(range(1, 6), cv_scores_rf, 's-', linewidth=2.5, markersize=10, label='Random Forest', color='forestgreen')
ax.set_xlabel('Fold', fontsize=11, fontweight='bold')
ax.set_ylabel('Accuracy', fontsize=11, fontweight='bold')
ax.set_title('Cross-Validation Scores (5-Fold)', fontsize=12, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_ylim([0.5, 1.0])
ax.set_xticks(range(1, 6))

plt.tight_layout()
plt.savefig(r'C:\Users\prtkt\Desktop\DAV Lab\2_accuracy_cv_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 2_accuracy_cv_comparison.png")
plt.show()

# ============ VISUALIZATION 3: Class Distribution with Pie Chart ============
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Bar chart
ax = axes[0]
class_counts = df['Demand_Category'].value_counts().sort_index()
colors = ['#90EE90', '#FFD700', '#FF6B6B']
bars = ax.bar([demand_labels[i] for i in class_counts.index], class_counts.values, 
              color=colors, edgecolor='black', linewidth=1.5)
ax.set_ylabel('Number of Countries', fontsize=11, fontweight='bold')
ax.set_title('Class Distribution: Demand Categories (Bar Chart)', fontsize=12, fontweight='bold')
ax.grid(axis='y', alpha=0.3)

for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{int(height)}', ha='center', va='bottom', fontweight='bold', fontsize=10)

# Pie chart
ax = axes[1]
wedges, texts, autotexts = ax.pie(class_counts.values, 
                                    labels=[demand_labels[i] for i in class_counts.index],
                                    autopct='%1.1f%%',
                                    colors=colors,
                                    startangle=90,
                                    textprops={'fontsize': 10, 'fontweight': 'bold'})
ax.set_title('Class Distribution: Demand Categories (Pie Chart)', fontsize=12, fontweight='bold')

for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')

plt.tight_layout()
plt.savefig(r'C:\Users\prtkt\Desktop\DAV Lab\3_class_distribution.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 3_class_distribution.png")
plt.show()

# ============ VISUALIZATION 4: Prediction Confidence Distribution ============
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Logistic Regression Confidence
ax = axes[0]
ax.hist(y_pred_proba_lr.max(axis=1), bins=20, color='steelblue', edgecolor='black', alpha=0.7)
ax.axvline(y_pred_proba_lr.max(axis=1).mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {y_pred_proba_lr.max(axis=1).mean():.3f}')
ax.set_xlabel('Prediction Confidence', fontsize=11, fontweight='bold')
ax.set_ylabel('Frequency', fontsize=11, fontweight='bold')
ax.set_title('Logistic Regression: Prediction Confidence Distribution', fontsize=12, fontweight='bold')
ax.legend()
ax.grid(axis='y', alpha=0.3)

# Random Forest Confidence
ax = axes[1]
ax.hist(y_pred_proba_rf.max(axis=1), bins=20, color='forestgreen', edgecolor='black', alpha=0.7)
ax.axvline(y_pred_proba_rf.max(axis=1).mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {y_pred_proba_rf.max(axis=1).mean():.3f}')
ax.set_xlabel('Prediction Confidence', fontsize=11, fontweight='bold')
ax.set_ylabel('Frequency', fontsize=11, fontweight='bold')
ax.set_title('Random Forest: Prediction Confidence Distribution', fontsize=12, fontweight='bold')
ax.legend()
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(r'C:\Users\prtkt\Desktop\DAV Lab\4_prediction_confidence.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 4_prediction_confidence.png")
plt.show()

# ============ VISUALIZATION 5: Feature Correlation Heatmap ============
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Original features correlation
ax = axes[0]
corr_matrix = df[feature_cols].corr()
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0, 
            square=True, ax=ax, cbar_kws={'label': 'Correlation'})
ax.set_title('Feature Correlation Heatmap', fontsize=12, fontweight='bold')

# Feature importance comparison
ax = axes[1]
comparison_df = pd.DataFrame({
    'Feature': feature_cols,
    'LR_Importance': np.abs(lr_model.coef_[0]),
    'RF_Importance': rf_model.feature_importances_
})

x = np.arange(len(comparison_df))
width = 0.35

ax.bar(x - width/2, comparison_df['LR_Importance'], width, label='Logistic Regression', color='steelblue', edgecolor='black')
ax.bar(x + width/2, comparison_df['RF_Importance'], width, label='Random Forest', color='forestgreen', edgecolor='black')

ax.set_xlabel('Features', fontsize=11, fontweight='bold')
ax.set_ylabel('Importance Score', fontsize=11, fontweight='bold')
ax.set_title('Feature Importance Comparison', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels([f.replace(' ', '\n') for f in feature_cols], fontsize=9)
ax.legend()
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(r'C:\Users\prtkt\Desktop\DAV Lab\5_correlation_importance.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 5_correlation_importance.png")
plt.show()

# ============ VISUALIZATION 6: PCA (Principal Component Analysis) ============
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Apply PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# PCA - Logistic Regression Predictions
ax = axes[0]
scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=y_pred_lr, cmap='viridis', s=100, alpha=0.6, edgecolors='black')
ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)', fontsize=11, fontweight='bold')
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)', fontsize=11, fontweight='bold')
ax.set_title('PCA Projection - Logistic Regression Predictions', fontsize=12, fontweight='bold')
cbar = plt.colorbar(scatter, ax=ax)
cbar.set_label('Predicted Class', fontweight='bold')
ax.grid(alpha=0.3)

# PCA - Random Forest Predictions
ax = axes[1]
scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=y_pred_rf, cmap='plasma', s=100, alpha=0.6, edgecolors='black')
ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)', fontsize=11, fontweight='bold')
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)', fontsize=11, fontweight='bold')
ax.set_title('PCA Projection - Random Forest Predictions', fontsize=12, fontweight='bold')
cbar = plt.colorbar(scatter, ax=ax)
cbar.set_label('Predicted Class', fontweight='bold')
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(r'C:\Users\prtkt\Desktop\DAV Lab\6_pca_projections.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 6_pca_projections.png")
plt.show()

# ============ VISUALIZATION 7: ROC Curves (One-vs-Rest) ============
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

from sklearn.preprocessing import label_binarize

# Binarize the output for multi-class ROC
y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
class_names = [demand_labels[i] for i in range(3)]
colors_roc = ['blue', 'red', 'green']

# Logistic Regression ROC
ax = axes[0]
for i, color in zip(range(3), colors_roc):
    y_proba = y_pred_proba_lr[:, i]
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_proba)
    roc_auc = auc(fpr, tpr)
    ax.plot(fpr, tpr, color=color, lw=2, label=f'{class_names[i]} (AUC = {roc_auc:.3f})')

ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
ax.set_xlabel('False Positive Rate', fontsize=11, fontweight='bold')
ax.set_ylabel('True Positive Rate', fontsize=11, fontweight='bold')
ax.set_title('ROC Curves - Logistic Regression (One-vs-Rest)', fontsize=12, fontweight='bold')
ax.legend(loc='lower right')
ax.grid(alpha=0.3)

# Random Forest ROC
ax = axes[1]
for i, color in zip(range(3), colors_roc):
    y_proba = y_pred_proba_rf[:, i]
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_proba)
    roc_auc = auc(fpr, tpr)
    ax.plot(fpr, tpr, color=color, lw=2, label=f'{class_names[i]} (AUC = {roc_auc:.3f})')

ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
ax.set_xlabel('False Positive Rate', fontsize=11, fontweight='bold')
ax.set_ylabel('True Positive Rate', fontsize=11, fontweight='bold')
ax.set_title('ROC Curves - Random Forest (One-vs-Rest)', fontsize=12, fontweight='bold')
ax.legend(loc='lower right')
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(r'C:\Users\prtkt\Desktop\DAV Lab\7_roc_curves.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 7_roc_curves.png")
plt.show()

# ============ VISUALIZATION 8: Precision-Recall per Class ============
fig, ax = plt.subplots(figsize=(12, 6))

metrics_per_class = []
for i in range(3):
    mask = y_test == i
    
    y_proba_lr = y_pred_proba_lr[:, i]
    y_proba_rf = y_pred_proba_rf[:, i]
    
    # Calculate precision and recall for each class
    tp_lr = np.sum((y_pred_lr == i) & (y_test == i))
    fp_lr = np.sum((y_pred_lr == i) & (y_test != i))
    fn_lr = np.sum((y_pred_lr != i) & (y_test == i))
    
    tp_rf = np.sum((y_pred_rf == i) & (y_test == i))
    fp_rf = np.sum((y_pred_rf == i) & (y_test != i))
    fn_rf = np.sum((y_pred_rf != i) & (y_test == i))
    
    precision_lr = tp_lr / (tp_lr + fp_lr) if (tp_lr + fp_lr) > 0 else 0
    recall_lr = tp_lr / (tp_lr + fn_lr) if (tp_lr + fn_lr) > 0 else 0
    
    precision_rf = tp_rf / (tp_rf + fp_rf) if (tp_rf + fp_rf) > 0 else 0
    recall_rf = tp_rf / (tp_rf + fn_rf) if (tp_rf + fn_rf) > 0 else 0
    
    metrics_per_class.append({
        'Class': class_names[i],
        'LR_Precision': precision_lr,
        'LR_Recall': recall_lr,
        'RF_Precision': precision_rf,
        'RF_Recall': recall_rf
    })

metrics_df = pd.DataFrame(metrics_per_class)

x = np.arange(len(metrics_df))
width = 0.2

ax.bar(x - 1.5*width, metrics_df['LR_Precision'], width, label='LR Precision', color='lightblue', edgecolor='black')
ax.bar(x - 0.5*width, metrics_df['LR_Recall'], width, label='LR Recall', color='steelblue', edgecolor='black')
ax.bar(x + 0.5*width, metrics_df['RF_Precision'], width, label='RF Precision', color='lightgreen', edgecolor='black')
ax.bar(x + 1.5*width, metrics_df['RF_Recall'], width, label='RF Recall', color='forestgreen', edgecolor='black')

ax.set_xlabel('Demand Categories', fontsize=11, fontweight='bold')
ax.set_ylabel('Score', fontsize=11, fontweight='bold')
ax.set_title('Precision and Recall per Class', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(metrics_df['Class'])
ax.legend()
ax.grid(axis='y', alpha=0.3)
ax.set_ylim([0, 1.1])

plt.tight_layout()
plt.savefig(r'C:\Users\prtkt\Desktop\DAV Lab\8_precision_recall_per_class.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 8_precision_recall_per_class.png")
plt.show()

# ============ VISUALIZATION 9: Model Prediction Agreement ============
fig, ax = plt.subplots(figsize=(10, 6))

# Create agreement matrix
agreement_matrix = np.zeros((3, 3))
for i in range(3):
    for j in range(3):
        agreement_matrix[i, j] = np.sum((y_pred_lr == i) & (y_pred_rf == j))

im = ax.imshow(agreement_matrix, cmap='YlOrRd', aspect='auto')
ax.set_xticks(range(3))
ax.set_yticks(range(3))
ax.set_xticklabels([f'{class_names[i]}' for i in range(3)])
ax.set_yticklabels([f'{class_names[i]}' for i in range(3)])
ax.set_xlabel('Random Forest Prediction', fontsize=11, fontweight='bold')
ax.set_ylabel('Logistic Regression Prediction', fontsize=11, fontweight='bold')
ax.set_title('Model Prediction Agreement Heatmap', fontsize=12, fontweight='bold')

# Add text annotations
for i in range(3):
    for j in range(3):
        text = ax.text(j, i, int(agreement_matrix[i, j]),
                      ha="center", va="center", color="black", fontweight='bold', fontsize=12)

plt.colorbar(im, ax=ax, label='Count')
plt.tight_layout()
plt.savefig(r'C:\Users\prtkt\Desktop\DAV Lab\9_prediction_agreement.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 9_prediction_agreement.png")
plt.show()

# ============ VISUALIZATION 10: Feature Distribution by Class ============
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('Feature Distributions by Demand Category', fontsize=14, fontweight='bold')

for idx, feature in enumerate(feature_cols):
    ax = axes[idx // 3, idx % 3]
    
    for cat_id in range(3):
        mask = y == cat_id
        ax.hist(X[mask][feature], bins=15, alpha=0.6, label=demand_labels[cat_id], edgecolor='black')
    
    ax.set_xlabel(feature, fontsize=10, fontweight='bold')
    ax.set_ylabel('Frequency', fontsize=10, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)

# Remove extra subplot
fig.delaxes(axes[1, 2])

plt.tight_layout()
plt.savefig(r'C:\Users\prtkt\Desktop\DAV Lab\10_feature_distributions.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 10_feature_distributions.png")
plt.show()

# ============================================================================
# SAVE PREDICTIONS AND RESULTS
# ============================================================================
print("\n" + "=" * 90)
print("SAVING RESULTS")
print("=" * 90)

# Full predictions DataFrame
results_df = df[['Rank', 'Country', 'Cost of Living Index']].copy()
results_df['True_Demand_Category'] = results_df.index.map(lambda x: demand_labels.get(df.iloc[x]['Demand_Category'], 'Unknown'))
results_df['LR_Prediction'] = 'N/A'
results_df['RF_Prediction'] = 'N/A'
results_df['LR_Confidence'] = 0.0
results_df['RF_Confidence'] = 0.0

# Fill predictions for test set
test_indices = X_test.index if hasattr(X_test, 'index') else list(range(len(y_test)))
for idx, test_idx in enumerate(test_indices):
    results_df.loc[test_idx, 'LR_Prediction'] = demand_labels[y_pred_lr[idx]]
    results_df.loc[test_idx, 'RF_Prediction'] = demand_labels[y_pred_rf[idx]]
    results_df.loc[test_idx, 'LR_Confidence'] = y_pred_proba_lr[idx].max()
    results_df.loc[test_idx, 'RF_Confidence'] = y_pred_proba_rf[idx].max()

results_df.to_csv(r'C:\Users\prtkt\Desktop\DAV Lab\classification_results.csv', index=False)
print("✓ Saved: classification_results.csv")

# ============================================================================
# SUMMARY AND INSIGHTS
# ============================================================================
print("\n" + "=" * 90)
print("CLASSIFICATION SUMMARY & INSIGHTS")
print("=" * 90)

print("\n✓ LOGISTIC REGRESSION (Linear Model):")
print(f"  • Test Accuracy: {lr_test_acc:.4f}")
print(f"  • Most Important Feature: {feature_cols[np.argmax(np.abs(lr_model.coef_[0]))]}")
print(f"  • Strengths: Fast, interpretable, probabilistic")
print(f"  • Use Case: When linear relationships exist in demand patterns")

print("\n✓ RANDOM FOREST (Non-Linear Model):")
print(f"  • Test Accuracy: {rf_test_acc:.4f}")
print(f"  • Most Important Feature: {feature_importance_rf.iloc[0]['Feature']}")
print(f"  • Strengths: Captures complex patterns, robust to outliers")
print(f"  • Use Case: When non-linear patterns exist in market behavior")

print("\n✓ KEY FINDINGS:")
print(f"  • {len(df[df['Demand_Category'] == 0])} countries in Low-Cost Markets")
print(f"  • {len(df[df['Demand_Category'] == 1])} countries in Medium-Cost Markets")
print(f"  • {len(df[df['Demand_Category'] == 2])} countries in High-Cost Markets")
print(f"  • Top predictor of demand: {feature_importance_rf.iloc[0]['Feature']}")
print(f"  • Best model: {'Random Forest' if rf_test_acc > lr_test_acc else 'Logistic Regression'} ({max(rf_test_acc, lr_test_acc):.4f} accuracy)")

print("\n✓ VISUALIZATIONS CREATED (10 different techniques):")
print("  1. Confusion Matrices & Feature Importance")
print("  2. Accuracy & Cross-Validation Comparison")
print("  3. Class Distribution (Bar & Pie Charts)")
print("  4. Prediction Confidence Distribution")
print("  5. Feature Correlation & Importance Comparison")
print("  6. PCA Projections")
print("  7. ROC Curves (One-vs-Rest)")
print("  8. Precision-Recall per Class")
print("  9. Model Prediction Agreement Heatmap")
print("  10. Feature Distributions by Class")

print("\n" + "=" * 90)
print("Classification Analysis Complete!")
print("=" * 90)