from collections import OrderedDict
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle
import os

def load_model(model_file='expense_optimization_model.pkl'):
    if os.path.exists(model_file):
        with open(model_file, 'rb') as f:
            model = pickle.load(f)
        return model
    return None

def train_expense_model(expenses_file, budget_file):
    expenses = pd.read_csv(expenses_file)
    budget = pd.read_csv(budget_file)

    budget.columns = [col.strip().lower() for col in budget.columns]
    if 'budgets' in budget.columns:
        budget.rename(columns={'budgets': 'budget'}, inplace=True)

    budget['budget'] = budget['budget'] * 12

    expenses['amount'] = pd.to_numeric(expenses['amount'], errors='coerce')
    expenses['date'] = pd.to_datetime(expenses['date'], format='%d-%m-%Y', errors='coerce')
    expenses['month'] = expenses['date'].dt.month
    expenses['year'] = expenses['date'].dt.year

    data = pd.merge(expenses, budget, on="category", how="left")

    features = ['month', 'year', 'amount', 'budget']
    target = 'amount'

    X = data[features]
    y = data[target]

    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    with open('expense_optimization_model.pkl', 'wb') as f:
        pickle.dump(model, f)

    return model

def predict_expenses(model, data):
    data['date'] = pd.to_datetime(data['date'], format='%d-%m-%Y', errors='coerce')
    data['month'] = data['date'].dt.month
    data['year'] = data['date'].dt.year
    data['amount'] = pd.to_numeric(data['amount'], errors='coerce')

    features = ['month', 'year', 'amount', 'budget']
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(data[features])

    predictions = model.predict(X_scaled)
    return predictions

def import_expenses_and_train_model(expenses_file, budget_file):
    model = load_model() or train_expense_model(expenses_file, budget_file)
    return model

def get_suggestion(status, difference):
    if status == "Over Budget":
        return "Consider reducing expenses in this category."
    elif status == "Under Budget":
        if abs(difference) < 0.05:
            return "Budget is perfectly aligned with expenses."
        else:
            return "You're spending less. Consider saving or reallocating the surplus."
    else:
        return "Great job staying on budget!"

def optimize_expenses(file_path_expenses, file_path_budget):
    model = import_expenses_and_train_model(file_path_expenses, file_path_budget)

    expenses_data = pd.read_csv(file_path_expenses)
    budget_data = pd.read_csv(file_path_budget)

    budget_data.columns = [col.strip().lower() for col in budget_data.columns]
    if 'budgets' in budget_data.columns:
        budget_data.rename(columns={'budgets': 'budget'}, inplace=True)

    budget_data['budget'] = budget_data['budget'] * 12

    merged_data = pd.merge(expenses_data, budget_data, on="category", how="left")
    merged_data['amount'] = pd.to_numeric(merged_data['amount'], errors='coerce')

    predictions = predict_expenses(model, merged_data)
    merged_data['optimized_expense'] = predictions

    category_summary = []
    for category, group in merged_data.groupby("category"):
        total_spent = group['amount'].sum()
        budget = group['budget'].iloc[0]
        difference = round(total_spent - budget, 2)
        status = "Over Budget" if difference > 0 else ("Under Budget" if difference < 0 else "Within Budget")
        suggestion = get_suggestion(status, difference)

        category_summary.append(OrderedDict([
            ("category", category),
            ("budget", round(budget, 2)),
            ("total_spent", round(total_spent, 2)),
            ("difference", difference),
            ("status", status),
            ("suggestion", suggestion)
        ]))

    total_spent = sum([entry["total_spent"] for entry in category_summary])
    total_budget = sum([entry["budget"] for entry in category_summary])
    total_difference = round(total_spent - total_budget, 2)
    total_status = "Over Budget" if total_difference > 0 else ("Under Budget" if total_difference < 0 else "Within Budget")
    overall_suggestion = get_suggestion(total_status, total_difference)

    total_summary = OrderedDict([
        ("category", "Total Summary"),
        ("budget", round(total_budget, 2)),
        ("total_spent", round(total_spent, 2)),
        ("difference", total_difference),
        ("status", total_status),
        ("suggestion", overall_suggestion)
    ])

    return {
        "category_summary": category_summary,
        "total_summary": total_summary
    }
