import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import streamlit as st

data = pd.read_excel(r"C:\Users\gadhu\Downloads\spam.xlsx")

data.drop_duplicates(inplace=True)
data.dropna(subset=['Category','Message'],inplace=True)
data['Category']=data['Category'].replace({'ham':'Not Spam','spam':'Spam'})

mess=data['Message'].astype(str)
cat=data['Category']

(mess_train,mess_test,cat_train,cat_test)=train_test_split(mess,cat,test_size=0.2,random_state=42)

cv=CountVectorizer(stop_words='english')
features_train=cv.fit_transform(mess_train)
#creating Model
model=MultinomialNB()
#train model
model.fit(features_train,cat_train)


#Test the model
features_test=cv.transform(mess_test)
#print(model.score(features_test,cat_test))
#predict data
def predicit(message):
 input_message=cv.transform([message]).toarray()
 result=model.predict(input_message)
 return result
output=predicit('congratulations,you won a lottery')
print(output)
st.title("email spam detection")
message=st.text_input("enter your email message")
if st.button("check message"):
 data=cv.transform([message])
 prediction=model.predict(data)
 if prediction[0]=="Spam":
  st.error("this is a spam email")
 else:
  st.success("this is not a spam email")





