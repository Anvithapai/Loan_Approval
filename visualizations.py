import pandas as pd
import matplotlib.pyplot as plt
import os

# Create folder for saving images
os.makedirs("graphs", exist_ok=True)

# Load dataset
data = pd.read_csv("dataset.csv")

# Preprocessing
data = data.ffill().bfill()
data['Dependents'] = data['Dependents'].replace('3+', 3)

# Convert Loan_Status if needed
if data['Loan_Status'].dtype == 'object':
    data['Loan_Status'] = data['Loan_Status'].map({'Y': 1, 'N': 0})

# Approval Distribution

approved = data['Loan_Status'].value_counts().sort_index()

plt.figure()
plt.bar(['Rejected', 'Approved'], approved)
plt.title("Loan Approval Distribution")
plt.xlabel("Status")
plt.ylabel("Count")
plt.savefig("graphs/loan_status.png")
plt.close()


# Credit History vs Approval

credit_approved = data[data['Loan_Status'] == 1]['Credit_History'].value_counts().sort_index()
credit_rejected = data[data['Loan_Status'] == 0]['Credit_History'].value_counts().sort_index()

labels = ['Bad Credit (0)', 'Good Credit (1)']

plt.figure()
plt.bar(labels, credit_rejected, label="Rejected")
plt.bar(labels, credit_approved, bottom=credit_rejected, label="Approved")
plt.title("Credit History Impact")
plt.xlabel("Credit History")
plt.ylabel("Count")
plt.legend()
plt.savefig("graphs/credit_history.png")
plt.close()


# Property Area Distribution

area_counts = data['Property_Area'].value_counts()
plt.figure()
plt.pie(area_counts, labels=area_counts.index, autopct='%1.1f%%')
plt.title("Property Area Distribution")
plt.savefig("graphs/property_area.png")
plt.close()


#Applicant Income Distribution

plt.figure()
plt.hist(data['ApplicantIncome'], bins=10)
plt.title("Applicant Income Distribution")
plt.xlabel("Income")
plt.ylabel("Frequency")
plt.savefig("graphs/income_distribution.png")
plt.close()

print(" All graphs saved in 'graphs' folder!")