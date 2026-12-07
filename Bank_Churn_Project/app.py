import streamlit as st, pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
st.set_page_config(page_title="Bank Churn Risk",page_icon="🏦",layout="wide")
st.title("🏦 Bank Customer Churn Prediction")
st.caption("Unified Mentor internship project — upload the official CSV to explore and estimate churn risk.")
file=st.file_uploader("Upload European_Bank.csv",type="csv")
if file is None: st.info("Upload the CSV to begin. Customer data is not bundled in this app."); st.stop()
df=pd.read_csv(file)
if "Exited" not in df: st.error("Required target column 'Exited' was not found."); st.stop()
x=df.drop(columns=["Exited","CustomerId","Surname","Year"],errors="ignore"); y=df.Exited.astype(int)
m1,m2,m3=st.columns(3); m1.metric("Customers",f"{len(df):,}"); m2.metric("Exited",f"{y.sum():,}"); m3.metric("Churn rate",f"{y.mean():.1%}")
st.subheader("Churn overview")
c1,c2=st.columns(2)
with c1: st.bar_chart(y.value_counts().rename(index={0:"Retained",1:"Exited"}))
with c2:
 if "Geography" in df: st.bar_chart(df.groupby("Geography").Exited.mean())
st.subheader("Data preview"); st.dataframe(df.drop(columns=["CustomerId","Surname"],errors="ignore").head(10),use_container_width=True)
cat=x.select_dtypes(include="object").columns.tolist(); num=x.select_dtypes(exclude="object").columns.tolist()
prep=ColumnTransformer([("num",Pipeline([("imp",SimpleImputer(strategy="median")),("scale",StandardScaler())]),num),
("cat",Pipeline([("imp",SimpleImputer(strategy="most_frequent")),("oh",OneHotEncoder(handle_unknown="ignore"))]),cat)])
model=Pipeline([("prep",prep),("model",GradientBoostingClassifier(n_estimators=150,learning_rate=.05,max_depth=2,random_state=42))])
a,b,c,d=train_test_split(x,y,test_size=.2,random_state=42,stratify=y); model.fit(a,c)
auc=roc_auc_score(d,model.predict_proba(b)[:,1]); st.metric("Gradient Boosting test ROC-AUC",f"{auc:.3f}")
st.caption("Stratified 80/20 holdout, random_state=42. This is a demonstration model.")
st.subheader("Individual customer risk calculator")
with st.form("risk"):
 vals={}; cols=st.columns(2)
 for i,f in enumerate(x.columns):
  with cols[i%2]:
   if f in cat: vals[f]=st.selectbox(f,sorted(x[f].dropna().astype(str).unique()))
   elif f in ["HasCrCard","IsActiveMember"]: vals[f]=st.selectbox(f,[0,1])
   else: vals[f]=st.number_input(f,value=float(pd.to_numeric(x[f],errors="coerce").median()))
 go=st.form_submit_button("Calculate churn probability")
if go:
 p=float(model.predict_proba(pd.DataFrame([vals]))[0,1]); st.metric("Estimated churn probability",f"{p:.1%}")
 if p>=.7: st.error("High predicted risk")
 elif p>=.4: st.warning("Medium predicted risk")
 else: st.success("Lower predicted risk")
 st.caption("Illustrative thresholds only; not validated operational bank policy.")
