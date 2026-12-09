import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import roc_curve, precision_recall_curve
from sklearn.calibration import calibration_curve
from lifepulse_core import RAW, URL, load_data, evaluate, scenario, threshold_metrics

st.set_page_config(page_title='LifePulse | Donation Research',page_icon='🩸',layout='wide')
RED='#a62447'; NAVY='#34334e'; ROSE='#efb6c4'
st.markdown('''<style>
.block-container{max-width:1250px;padding-top:2rem} .hero{background:linear-gradient(115deg,#47152c,#a62447);color:white;border-radius:22px;padding:36px;margin-bottom:24px} .hero h1{color:white;font-size:3rem;margin:4px 0} .hero p{color:#f9dbe3;margin:0} [data-testid="stMetric"]{border:1px solid #dcb8c2;border-radius:15px;padding:15px} </style>
<div class="hero"><p>RESEARCH STUDIO / HEALTHCARE ANALYTICS</p><h1>LifePulse</h1><p>Explore donation behaviour through statistical learning and transparent evaluation.</p></div>''',unsafe_allow_html=True)
st.caption('Caroline Micheal Manjari · MSc Data Science dissertation companion · Historical UCI benchmark')
st.sidebar.title('LifePulse / Studio')
page=st.sidebar.radio('Explore',['Overview','Data explorer','Model benchmark','Scenario lab','Threshold lab','Research archive'])
st.sidebar.caption('Educational research only. No medical eligibility assessment, real donor scoring or clinical deployment.')
@st.cache_data(show_spinner=False)
def data(): return load_data()
@st.cache_resource(show_spinner=False)
def benchmark(_df): return evaluate(_df)

def show(fig):
    fig.update_layout(margin=dict(l=10,r=10,t=45,b=10),legend_title_text='')
    st.plotly_chart(fig,use_container_width=True)

def historical():
    st.subheader('Original research archive')
    st.write('Dissertation: Predicting Blood Donation Behaviour Using Machine Learning: A Comprehensive Analysis of RFMTC Features, Model Evaluation & Clinical Deployment Strategy (April 2026).')
    st.markdown('[Dissertation PDF](https://github.com/caroline-18/Blood-Donation-Prediction/blob/main/blood_donation_paper.pdf) · [Original notebook](https://github.com/caroline-18/Blood-Donation-Prediction/blob/main/blood_donation_notebook.ipynb)')
    st.warning('Historical numbers below are reported, not independently validated. The notebook bootstraps before splitting, creating train/test overlap risk. Dissertation text also reports inconsistent sample sizes. Do not compare these scores as if the protocols were identical.')
    old=pd.DataFrame({'Model':['LightGBM','XGBoost','Gradient Boosting','Random Forest','Logistic Regression','Extra Trees','SVM (RBF)','MLP','KNN','AdaBoost','Naive Bayes'], 'Dissertation AUC':[.812,.808,.801,.795,.789,.781,.778,.769,.751,.745,.718], 'Notebook AUC':[np.nan,np.nan,.9301,.9787,.7658,.8371,.7939,.9309,.9679,.7999,.7432]})
    st.dataframe(old,hide_index=True,use_container_width=True)
    st.caption('Dissertation Table 9.1 and notebook final leaderboard. Blank entries were not present in the saved notebook leaderboard.')
    st.markdown('**Original methods:** RFMTC, bootstrap augmentation, SMOTE, 10-fold CV, calibration, SHAP, TPOT. The companion benchmark deliberately uses a different, grouped split and no augmentation.')

if page=='Research archive':
    historical(); st.stop()
try:
    with st.spinner('Loading original UCI benchmark…'): df=data()
except Exception as e:
    st.error(f'Could not load the original UCI dataset: {e}')
    st.markdown('Download [the original dataset](https://archive.ics.uci.edu/dataset/176/blood+transfusion+service+center), extract `transfusion.data` and commit it to the repository root. Then restart the app.')
    st.stop()
df['Outcome']=df.target.map({0:'Did not donate',1:'Donated'})
if page=='Overview':
    a,b,c,d=st.columns(4); a.metric('Original records',len(df)); b.metric('Positive outcomes',int(df.target.sum())); c.metric('Observed rate',f'{df.target.mean():.1%}'); d.metric('Raw predictors',4)
    st.info('Target: whether a recorded donor donated in March 2007 in the historical Taiwan dataset. This is not a prediction of eligibility or a current real-world donation probability.')
    l,r=st.columns([1,1.4])
    with l:
        counts=df.Outcome.value_counts().rename_axis('Outcome').reset_index(name='Count')
        show(px.pie(counts,names='Outcome',values='Count',hole=.68,title='Observed class distribution',color='Outcome',color_discrete_map={'Donated':RED,'Did not donate':NAVY}))
    with r:
        show(px.box(df,x='Outcome',y='Recency',color='Outcome',title='Recency by historical outcome',color_discrete_map={'Donated':RED,'Did not donate':NAVY}))
    st.subheader('Research workflow'); st.write('Original UCI records → grouped train/test split → engineered RFMTC features → fold-local preprocessing → model comparison → held-out diagnostics.')
    st.caption('Identical feature records stay together; no bootstrap or synthetic oversampling is used in the companion benchmark.')
elif page=='Data explorer':
    st.subheader('Explore the original records')
    f=st.selectbox('Feature',RAW); outcomes=st.multiselect('Observed outcome',list(df.Outcome.unique()),default=list(df.Outcome.unique())); v=df[df.Outcome.isin(outcomes)]
    if v.empty: st.warning('Select an outcome to explore.'); st.stop()
    a,b=st.columns(2)
    with a: show(px.histogram(v,x=f,color='Outcome',barmode='overlay',opacity=.7,color_discrete_sequence=[NAVY,RED],title='Feature distribution'))
    with b: show(px.box(v,x='Outcome',y=f,color='Outcome',color_discrete_sequence=[NAVY,RED],title='Outcome comparison'))
    corr=v[RAW+['target']].corr(); show(go.Figure(go.Heatmap(z=corr.values,x=corr.columns,y=corr.index,zmin=-1,zmax=1,colorscale='RdBu',reversescale=True,text=np.round(corr.values,2),texttemplate='%{text}')).update_layout(title='Pearson correlation'))
    st.dataframe(v.groupby('Outcome')[RAW].agg(['mean','median']).round(2),use_container_width=True)
    st.download_button('Download filtered benchmark CSV',v.drop(columns='Outcome').to_csv(index=False),'lifepulse_benchmark.csv','text/csv')
else:
    with st.spinner('Fitting grouped benchmark (cached after first run)…'): result=benchmark(df)
    y=result['y']; p=result['scores']['Logistic Regression']; model=result['models']['Logistic Regression']
    if page=='Model benchmark':
        st.subheader('Companion evaluation · original data only')
        a,b,c=st.columns(3);a.metric('Training records',result['train_n']);b.metric('Held-out records',result['test_n']);c.metric('Identical-feature groups',result['groups'])
        st.caption('Five-fold stratified group CV within training data; one held-out fold from a four-fold stratified group split. Fixed model settings, no tuning on held-out records. SVM uses decision scores, not probabilities.')
        st.dataframe(result['results'].round(4),hide_index=True,use_container_width=True)
        st.download_button('Download benchmark metrics',result['results'].to_csv(index=False),'model_metrics.csv','text/csv')
        roc=go.Figure();pr=go.Figure()
        for name,s in result['scores'].items():
            x,z,_=roc_curve(y,s);roc.add_scatter(x=x,y=z,name=name,mode='lines');pp,rr,_=precision_recall_curve(y,s);pr.add_scatter(x=rr,y=pp,name=name,mode='lines')
        roc.add_scatter(x=[0,1],y=[0,1],name='Chance',line=dict(dash='dash'));pr.add_hline(y=float(y.mean()),line_dash='dash')
        a,b=st.columns(2)
        with a: show(roc.update_layout(title='Held-out ROC',xaxis_title='False positive rate',yaxis_title='True positive rate'))
        with b: show(pr.update_layout(title='Held-out precision–recall',xaxis_title='Recall',yaxis_title='Precision'))
        c=go.Figure();c.add_scatter(x=[0,1],y=[0,1],name='Ideal',line=dict(dash='dash'))
        for name in ['Logistic Regression','Random Forest','Gradient Boosting']:
            obs,pred=calibration_curve(y,result['scores'][name],n_bins=5,strategy='quantile');c.add_scatter(x=pred,y=obs,name=name,mode='lines+markers')
        show(c.update_layout(title='Reliability diagram (uncalibrated scores)',xaxis_title='Mean model probability',yaxis_title='Observed positive fraction'))
        st.caption(f'Constant training-prevalence Brier benchmark: {result["baseline_brier"]:.3f}. Small test sample; no external validation.')
    elif page=='Scenario lab':
        st.subheader('Hypothetical RFMTC scenario')
        st.warning('Use fictional values only. The score represents a historical benchmark model output, not a personal medical or future donation assessment.')
        a,b,c=st.columns(3)
        with a: t=st.slider('Months since first donation',2,98,36)
        with b: r=st.slider('Months since last donation',0,min(74,t),min(4,t))
        with c: f=st.slider('Historical donation count',1,50,6)
        s,contrib,features=scenario(model,r,f,t)
        st.metric('Illustrative model score',f'{s:.1%}');st.caption('Uncalibrated logistic regression output; not a validated real-world probability.')
        st.write(f'Historical dataset volume convention: {250*f:,} cc (derived from frequency).')
        contrib['Direction']=np.where(contrib['Log-odds contribution']>=0,'Positive','Negative')
        show(px.bar(contrib,x='Log-odds contribution',y='Feature',orientation='h',color='Direction',color_discrete_map={'Positive':RED,'Negative':NAVY},title='Exact additive linear-model explanation'))
        st.caption('Contributions = standardized input × fitted coefficient. Correlated features are not causal effects; this is not SHAP.')
        st.dataframe(features.round(3),hide_index=True,use_container_width=True)
        st.subheader('Recency sensitivity'); rs=list(range(min(t,74)+1)); vals=[scenario(model,v,f,t)[0] for v in rs]
        show(px.line(x=rs,y=vals,labels={'x':'Recency (months)','y':'Model score'},title='Changing recency while holding other inputs fixed'))
    else:
        st.subheader('Threshold lab · held-out benchmark')
        st.caption('Threshold changes illustrate trade-offs on historical observations only. Do not select a deployment threshold using these results.')
        name=st.selectbox('Model',['Logistic Regression','Random Forest','Gradient Boosting']);p=result['scores'][name];t=st.slider('Illustrative threshold',.05,.95,.35,.01);m=threshold_metrics(y,p,t)
        a,b,c=st.columns(3);a.metric('Precision',f'{m["precision"]:.1%}');b.metric('Recall',f'{m["recall"]:.1%}');c.metric('F1',f'{m["f1"]:.3f}')
        z=[[m['TN'],m['FP']],[m['FN'],m['TP']]]
        show(go.Figure(go.Heatmap(z=z,x=['Predicted 0','Predicted 1'],y=['Actual 0','Actual 1'],text=z,texttemplate='%{text}',colorscale='Reds')).update_layout(title='Confusion matrix'))
        ts=np.linspace(.05,.95,91);sweep=pd.DataFrame([{'Threshold':v,**threshold_metrics(y,p,v)} for v in ts]);show(px.line(sweep,x='Threshold',y=['precision','recall','f1'],title='Threshold trade-offs'))
        st.download_button('Download threshold sweep',sweep.to_csv(index=False),'threshold_sweep.csv','text/csv')
st.divider(); st.caption('Data: I-Cheng Yeh (2008), Blood Transfusion Service Center, UCI Machine Learning Repository, DOI: 10.24432/C5GS39, CC BY 4.0. Research demonstration; not a medical device.')
