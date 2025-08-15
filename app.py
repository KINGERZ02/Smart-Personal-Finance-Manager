from flask import Flask, request, Response
from csv_import import optimize_expenses
import os
import json
import numpy as np

app = Flask(__name__)

UPLOAD_FOLDER = './uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

OUTPUT_FILE_PATH = 'optimized_expenses_response.json'

@app.route('/optimize_expenses', methods=['POST'])
def optimize_expenses_route():
    expenses_file = request.files.get('expenses_file')
    budget_file = request.files.get('budget_file')

    print("📂 Expenses file received:", expenses_file)
    print("📂 Budget file received:", budget_file)

    if not expenses_file or not budget_file:
        return Response(json.dumps({"error": "Both expenses and budget files are required"}), status=400, mimetype='application/json')

    try:
        expenses_content = expenses_file.read().decode('utf-8')
        budget_content = budget_file.read().decode('utf-8')

        print("\n🔍 First few lines of expenses file:\n", expenses_content[:200])
        print("\n🔍 First few lines of budget file:\n", budget_content[:200])

        expenses_file.seek(0)
        budget_file.seek(0)
    except Exception as e:
        return Response(json.dumps({"error": f"File reading error: {str(e)}"}), status=500, mimetype='application/json')

    expenses_file_path = os.path.join(UPLOAD_FOLDER, 'expenses.csv')
    budget_file_path = os.path.join(UPLOAD_FOLDER, 'budget.csv')

    expenses_file.save(expenses_file_path)
    budget_file.save(budget_file_path)

    try:
        optimized_expenses = optimize_expenses(expenses_file_path, budget_file_path)

        def convert_np_int64(obj):
            if isinstance(obj, dict):
                return {k: convert_np_int64(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_np_int64(i) for i in obj]
            elif isinstance(obj, np.integer):
                return int(obj)
            return obj

        optimized_expenses = convert_np_int64(optimized_expenses)

        with open(OUTPUT_FILE_PATH, 'w') as output_file:
            json.dump(optimized_expenses, output_file, indent=4)

        return Response(json.dumps(optimized_expenses, indent=4), mimetype='application/json')

    except Exception as e:
        return Response(json.dumps({"error": f"Processing failed: {str(e)}"}), status=500, mimetype='application/json')


if __name__ == '__main__':
    app.run(debug=True)
