#import pandas to work with table content
import pandas as pd

#Read csv file and assign a variable
df = pd.read_csv("/content/dataset_numeric.csv")

#print the csv file
df

#then use Exploratory Data Analysis(EDA)
df.head()
df.info()
df.Describes()
df.tail()
df.isnull().sum()

#Find missing values by import missingno
import missingno as mg

#Show missing value by Bar graph
mg.bar(df)

#To show missing values by matrix
mg.matrix(df)

#Then split X and Y , X is a features and Y is a lable
X = df.drop("Outcome",axis=1)
Y = ["Outcome"]

# For glance print X and Y
X
Y

#Then split the data into four as train and test using sklearn
from sklearn.model_selection import train_test_split
X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size=0.20)

#Use decition tree classifier
from sklearn.tree import DecisionTreeClassifier
dtc = DecisionTreeClassifier()

#Then use fit for read the train data to algorithm
dtc.fit(X_train,Y_train)

# Now using X_test predict the y
Y_pred = dtc.predict(X_test)

#Then import sk.learn.metrics to find accuracy_score , confusion_matrix
from sklearn.metrics import accuracy_score,confusion_matrix
accuracy_score(Y_pred,Y_test)
confusion_matrix(Y_pred,Y_pred)
