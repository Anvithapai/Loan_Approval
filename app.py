from flask import Flask, render_template, request
import pickle
import numpy as np
from datetime import datetime

app = Flask(__name__)

# Load trained model & scaler
model = pickle.load(open("loan_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))



# REAL-WORLD LOAN ANALYSIS


def calculate_financial_metrics(app_income, co_income, loan_amount, term):
    """
    Calculate EMI, total income, debt ratio etc.
    """

    total_income = app_income + co_income

    # Annual interest rate assumption
    annual_interest = 10.5

    # Convert term to months
    months = term

    # Monthly interest
    r = annual_interest / (12 * 100)

    # Loan amount in rupees
    principal = loan_amount * 1000

    # EMI Formula
    if r > 0:
        emi = (principal * r * ((1 + r) ** months)) / (((1 + r) ** months) - 1)
    else:
        emi = principal / months

    # FOIR = Fixed Obligation to Income Ratio
    foir = (emi / total_income) * 100 if total_income > 0 else 100

    return {
        "total_income": round(total_income, 2),
        "emi": round(emi, 2),
        "foir": round(foir, 2)
    }



# DECISION ENGINE


def get_advanced_reason(data, prediction, metrics):

    reasons = []
    warnings = []
    score = 0

    credit = data[9]
    income = metrics["total_income"]
    loan_amount = data[7]
    foir = metrics["foir"]
    dependents = data[2]
    education = data[3]
    self_employed = data[4]

    
    # CREDIT SCORE LOGIC
   
    if credit == 1:
        reasons.append("Excellent credit history")
        score += 35
    else:
        warnings.append("Poor credit history")
        score -= 40

   
    # INCOME ANALYSIS
   
    if income >= 8000:
        reasons.append("Strong monthly income")
        score += 25

    elif income >= 5000:
        reasons.append("Stable income")
        score += 15

    else:
        warnings.append("Income is below preferred level")
        score -= 15

   
    # LOAN BURDEN ANALYSIS
   
    if foir < 35:
        reasons.append("Healthy repayment capacity")
        score += 20

    elif foir < 50:
        reasons.append("Moderate repayment burden")
        score += 5

    else:
        warnings.append("High EMI compared to income")
        score -= 25

    
    # LOAN AMOUNT
   
    if loan_amount <= 150:
        reasons.append("Requested loan amount is reasonable")
        score += 10

    elif loan_amount > 300:
        warnings.append("Very high loan amount requested")
        score -= 15

   
    # DEPENDENTS
   
    if dependents >= 3:
        warnings.append("Higher financial responsibility due to dependents")
        score -= 5

   
    # EDUCATION
  
    if education == 1:
        reasons.append("Graduate applicant")
        score += 5

   
    # SELF EMPLOYED RISK
   
    if self_employed == 1:
        warnings.append("Self-employment income may vary")
        score -= 3

    # FINAL DECISION MESSAGE
  

    if prediction == 1:
        decision = "APPROVED"
        summary = (
            f"Loan approved based on financial stability, "
            f"repayment capacity, and risk assessment."
        )
    else:
        decision = "REJECTED"
        summary = (
            f"Loan rejected due to financial risk factors "
            f"and repayment concerns."
        )

    return {
        "decision": decision,
        "summary": summary,
        "positive_reasons": reasons,
        "risk_factors": warnings,
        "score": max(0, min(100, score + 50))
    }


# CREDIT RISK CATEGORY


def get_risk_level(score):

    if score >= 80:
        return "Low Risk"

    elif score >= 60:
        return "Medium Risk"

    else:
        return "High Risk"


# HOME PAGE


@app.route('/')
def home():
    return render_template(
        "index.html",
        form_data={}
    )



# PREDICTION ROUTE


@app.route('/predict', methods=['POST'])
def predict():

    try:

        form_data = request.form

        loan_id = form_data['Loan_ID']

        
        # INPUT DATA
      

        data = [
            float(form_data['Gender']),
            float(form_data['Married']),
            float(form_data['Dependents']),
            float(form_data['Education']),
            float(form_data['Self_Employed']),
            float(form_data['ApplicantIncome']),
            float(form_data['CoapplicantIncome']),
            float(form_data['LoanAmount']),
            float(form_data['Loan_Amount_Term']),
            float(form_data['Credit_History']),
            float(form_data['Property_Area'])
        ]

       
        # SCALE INPUT
        

        final_data = scaler.transform([data])

        # MODEL PREDICTION
       
        prediction = model.predict(final_data)[0]

        probability = model.predict_proba(final_data)[0][1]

        
        # FINANCIAL METRICS

        metrics = calculate_financial_metrics(
            app_income=data[5],
            co_income=data[6],
            loan_amount=data[7],
            term=data[8]
        )

        
        # EXPLAINABILITY
       

        analysis = get_advanced_reason(
            data,
            prediction,
            metrics
        )

        risk_level = get_risk_level(
            analysis["score"]
        )

        # FINAL RESULT
    

        if prediction == 1:

            result = (
                f"Loan ID {loan_id} → LOAN APPROVED "
                f"({probability * 100:.2f}% confidence)"
            )

            css_class = "approved"

        else:

            result = (
                f"Loan ID {loan_id} → LOAN REJECTED "
                f"({(1 - probability) * 100:.2f}% confidence)"
            )

            css_class = "rejected"

       
        # CURRENT DATE
       

        today = datetime.now().strftime("%d-%m-%Y %I:%M %p")

       
        # RETURN RESULT
       

        return render_template(

            "index.html",

            prediction_text=result,

            css_class=css_class,

            form_data=form_data,

            # Financial Data
            total_income=metrics["total_income"],
            emi=metrics["emi"],
            foir=metrics["foir"],

            # AI Analysis
            summary=analysis["summary"],
            positives=analysis["positive_reasons"],
            risks=analysis["risk_factors"],
            score=analysis["score"],
            risk_level=risk_level,

            # Date
            generated_on=today
        )

    except Exception as e:

        return render_template(
            "index.html",
            prediction_text=f"Error: {str(e)}",
            css_class="rejected",
            form_data=request.form
        )

if __name__ == "__main__":
    app.run(debug=True)