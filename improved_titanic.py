#引入 pandas 用于数据处理，scikit-learn 用于机器学习（包括缺失值填充、模型、评估），
# matplotlib/seaborn 用于可视化。
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
df = pd.read_csv("data/train.csv")

# 特征工程函数
# 从名字中提取标题（如 Mr, Mrs），并归类（Rare, Miss, Mrs）。
# 计算家庭大小（SibSp + Parch + 1）。
# 创建“是否独身”标志。
# 将年龄分箱（儿童、青少年、成人、老人）。
# 计算每人票价（Fare / FamilySize）。
#删除无关列（Name, Ticket, Cabin, PassengerId）
# Feature Engineering
def feature_engineering(df):
    # Extract title from name
    df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
    df['Title'] = df['Title'].replace(['Lady', 'Countess','Capt', 'Col','Don', 'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona'], 'Rare')
    df['Title'] = df['Title'].replace('Mlle', 'Miss')
    df['Title'] = df['Title'].replace('Ms', 'Miss')
    df['Title'] = df['Title'].replace('Mme', 'Mrs')
    
    # Family size
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    
    # Is alone
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    
    # Age bins
    df['AgeBin'] = pd.cut(df['Age'], bins=[0,12,20,40,120], labels=['Child','Teenage','Adult','Elder'])
    
    # Fare per person
    df['FarePerPerson'] = df['Fare'] / df['FamilySize']
    
    # Drop unnecessary columns
    df = df.drop(['Name', 'Ticket', 'Cabin', 'PassengerId'], axis=1)
    
    return df

df = feature_engineering(df)

#处理缺失值：使用中位数填充年龄和票价，众数填充登船港口
# Handle missing values
imputer = SimpleImputer(strategy='median')
df[['Age']] = imputer.fit_transform(df[['Age']])
df[['Fare']] = imputer.fit_transform(df[['Fare']])
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# Encode categorical variables
df = pd.get_dummies(df, columns=['Sex', 'Embarked', 'Title', 'AgeBin'], drop_first=True)

#准备数据：分离特征和目标，分割为训练/测试集（80/20）。
# Prepare data for modeling
X = df.drop('Survived', axis=1)
y = df['Survived']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#特征选择：训练随机森林，计算特征重要性，选择前10个最重要特征（减少过拟合，提高效率）。
# Feature selection using Random Forest importance
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
importances = rf.feature_importances_
indices = np.argsort(importances)[::-1]

# Select top features
top_features = 10  # Adjust as needed
selected_features = X_train.columns[indices[:top_features]]
X_train_selected = X_train[selected_features]
X_test_selected = X_test[selected_features]

# Models
models = {
    'Logistic Regression': LogisticRegression(random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'SVM': SVC(probability=True, random_state=42)
}

#训练和评估：对每个模型训练，预测，打印分类报告（精确率、召回率、F1）和ROC-AUC（衡量分类性能）。
# Train and evaluate
for name, model in models.items():
    model.fit(X_train_selected, y_train)
    y_pred = model.predict(X_test_selected)
    y_pred_proba = model.predict_proba(X_test_selected)[:, 1]
    
    print(f"\n{name}:")
    print(classification_report(y_test, y_pred))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_pred_proba):.4f}")

#绘制随机森林的特征重要性条形图，帮助理解哪些特征最关键。
# Feature importance plot for Random Forest
plt.figure(figsize=(10, 6))
plt.title("Feature Importances")
plt.bar(range(len(selected_features)), importances[indices[:top_features]], align="center")
plt.xticks(range(len(selected_features)), selected_features, rotation=45)
plt.tight_layout()
plt.show()

#改进的优势
#更全面的数据清理和理解：
#优势：原始代码简单删除缺失值，可能丢失信息。这里使用智能填充（中位数/众数），保留更多数据；特征工程添加有意义的变量（如标题、家庭大小），捕捉隐藏模式，提高模型准确性（例如，标题可能与社会地位相关）。这使项目更“真实”，展示数据科学技能。
#量化影响：在 Titanic 数据集上，特征工程可能将准确率从 70% 提升到 80%+，因为新特征提供更多上下文。
#特征工程/选择：
#优势：添加多项式/交互项（代码中可扩展，如 PolynomialFeatures）；使用随机森林重要性自动选择特征，避免手动猜测，减少噪声，提高泛化能力（防止过拟合）。原始代码无选择，这里减少特征数量，提高效率（训练更快，模型更简单）。
#量化影响：选择前10个特征可能将模型复杂度降低 50%，同时保持性能，适合生产环境。
#更多算法和集成：
#优势：不仅有逻辑回归，还比较随机森林和SVM，使用交叉验证（代码中可添加 cross_val_score）和网格搜索（可扩展 GridSearchCV），提供全面评估。集成方法（如投票分类器）可进一步提升性能。原始代码仅展示单个模型，这里展示端到端比较，适合简历展示“模型选择”技能。
#量化影响：随机森林可能比逻辑回归高 5-10% 准确率；ROC-AUC 提供更好评估（>0.8 表示良好），比简单准确率更可靠。

#总体优势：
#可重现性和专业性：脚本化便于运行、测试和部署；添加可视化和指标，使项目“完整”。
#突出价值：展示从数据处理到模型评估的全流程，突出技能如特征工程、模型调优。
#扩展性：易添加网格搜索、管道（Pipeline）或部署代码。