import numpy as np
import pandas as pd

#Academic performance predictor
 
data = {
  'Study_hours': [2,4,6,8,10,3,7,9,1,5],
  'Sleep_Hours': [6,7,8,7,8,5,8,9,4,7],
  'Attendance' : [70,80,85,90,95,60,88,92,50,75],
  'Final_Score' : [65,72,82,88,95,55,85,93,45,70]
}

df = pd.DataFrame(data)
print("----The Pandas DataFrame----")
print(df)
print(f'\nShape:{df.shape}')

df.to_csv('Students.csv', index=False)
print("The file'Student.csv' has been successfully saved")

Matrix_data = df.to_numpy()
print("\n---The Numpy Matrix is ready----")
print(Matrix_data)
print(f"Shape: {Matrix_data.shape}")

df = pd.read_csv('Students.csv')
x_raw = df.drop('Final_Score', axis=1).to_numpy()
y_raw = df[['Final_Score']].to_numpy()

x_max = x_raw.max(axis=0)
y_max = y_raw.max(axis=0)

X = x_raw / x_max
Y = y_raw / y_max

weights = np.random.rand(3,1)
learning_rate = 0.1

for i in range(10000):

    y_pred = np.dot(X,weights)
    error = y_pred - Y
    gradient = np.dot(X.T, error) / len(X)
    weights = weights - (learning_rate * gradient)

    if i % 1000 == 0:
        current_loss = np.mean(np.abs(error * y_max))
        print(f"Epoch{i}: Error is {current_loss}Marks")

print("-------------------------------------------------")
print(f'Final weights:\n{weights}')

new_student = np.array([8,8,80])

print(f'\nNew Student raw: {new_student}')

new_student_norm = new_student / x_max

prediction_norm = np.dot(new_student_norm, weights)

Final_score = prediction_norm * y_max

print(f"Predicted Marks: {Final_score}Marks")


