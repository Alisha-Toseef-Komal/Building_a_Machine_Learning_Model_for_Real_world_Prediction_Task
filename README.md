Heart Disease Prediction Using Machine  Learning
Objective
The goal of this project was to build a machine learning model capable of predicting whether an individual has heart disease or not, based on medical attributes. This involved performing the complete machine learning pipeline including data preprocessing, feature scaling, exploratory data analysis (EDA), training and evaluating multiple models, and performing hyperparameter tuning. The dataset used was the Heart Disease dataset, which is publicly available from the UCI Machine Learning Repository and accessible through a GitHub raw link.
________________________________________
Dataset Description
The dataset used for this project was loaded directly from an online GitHub repository, which removes the need for manual file uploads. It contains 303 records, each representing a patient with 13 medical features such as age, cholesterol level, resting blood pressure, maximum heart rate, and more. The target variable is named target, where a value of 1 indicates the presence of heart disease and 0 indicates its absence.
________________________________________
Step 1: Importing Libraries
The first step involved importing essential Python libraries required for data handling, visualization, and machine learning. These included pandas and numpy for data manipulation, matplotlib and seaborn for visualization, and scikit-learn modules for preprocessing, model training, evaluation, and tuning.
________________________________________
Step 2: Loading the Dataset
The dataset was loaded directly from a GitHub raw URL using pandas.read_csv(). The command df.head() was used to preview the first few rows of the dataset to verify that the data had loaded correctly. This confirmed that the data was structured and ready for further processing.
________________________________________
Step 3: Data Preprocessing
To ensure the dataset was clean and ready for model training, duplicates were removed using the drop_duplicates() function. Then, the dataset was checked for missing values using df.isnull().sum().sum(), which confirmed that there were no missing entries. After cleaning, the features (X) and target variable (y) were separated. Feature scaling was then applied using StandardScaler from sklearn.preprocessing to normalize the data, ensuring that features with larger numeric ranges did not dominate others. Finally, the data was split into training and testing sets using an 80/20 ratio through train_test_split.
________________________________________
Step 4: Exploratory Data Analysis (EDA)
For exploratory data analysis, a correlation heatmap was created using seaborn.heatmap() to visualize the relationships between different features. This helped to identify which features were strongly correlated with the target variable and with each other. For instance, features such as chest pain type (cp) and maximum heart rate (thalach) showed strong correlation with the likelihood of having heart disease. Understanding these relationships helped inform both feature selection and model interpretation.
________________________________________
Step 5: Model Training
Three different machine learning models were trained on the dataset:
1.	Decision Tree Classifier
2.	Random Forest Classifier
3.	Logistic Regression
Each model was trained using the training portion of the data. The models were stored in a dictionary and trained using a loop to maintain clean and consistent code. This approach made it easy to evaluate and compare their performance later on.
________________________________________
Step 6: Model Evaluation
After training, each model was evaluated using predictions on the test data. The evaluation metrics included the confusion matrix and a classification report showing accuracy, precision, recall, and F1-score. These metrics provided a comprehensive view of how well each model performed. The Random Forest classifier generally showed the best performance across all metrics, followed closely by Logistic Regression. Decision Tree also performed reasonably but was slightly less accurate compared to the other two.
________________________________________
Step 7: Feature Importance (Random Forest)
To understand which features contributed the most to the predictions, feature importance was extracted from the trained Random Forest model. The feature_importances_ attribute was used, and the values were visualized using a horizontal bar chart. This visualization revealed that features such as chest pain type (cp), maximum heart rate (thalach), and ST depression (oldpeak) were among the most influential in predicting heart disease. This insight is valuable for both medical professionals and machine learning practitioners, as it highlights which attributes should be prioritized in diagnosis and modeling.
________________________________________
Step 8: Hyperparameter Tuning (Bonus)
As an additional step, hyperparameter tuning was performed on the Random Forest model using GridSearchCV. A grid of parameter values was defined, including different numbers of trees (n_estimators), maximum tree depths (max_depth), and minimum samples required to split a node (min_samples_split). GridSearchCV ran a five-fold cross-validation to find the combination of parameters that resulted in the highest average accuracy. The best parameters and corresponding accuracy score were printed at the end. This step improved the model’s performance and ensured that it was not overfitting or underfitting the data.
________________________________________
Conclusion
This project successfully implemented a complete machine learning workflow for a real-world prediction task using the Heart Disease dataset. The data was cleaned, scaled, and visualized. Three classification models were trained, evaluated, and compared. Among them, the Random Forest model performed the best and was further improved through hyperparameter tuning using GridSearchCV. The project also included a feature importance analysis, which provided useful insights into which medical factors contribute most to heart disease prediction. The final notebook is well-commented, reproducible, and requires no file uploads since it loads data from an online source. It is ready for submission as a complete machine learning project.
________________________________________

