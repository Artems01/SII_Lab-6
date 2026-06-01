import pickle
import csv

with open('data/q_table.pkl', 'rb') as f:
    q_table = pickle.load(f)

# Определяем размер доски (предположим 5x5 = 25 ячеек)
BOARD_SIZE = 5

with open('q_table_readable.csv', 'w', newline='') as f:
    writer = csv.writer(f)

    # Заголовки: Cell_0, Cell_1, ..., Cell_24, Action, Q-Value
    headers = [f'Cell_{i}' for i in range(BOARD_SIZE * BOARD_SIZE)]
    headers += ['Action', 'Q-Value']
    writer.writerow(headers)

    for (state, action), value in q_table.items():
        row = [int(x) for x in state]  # Конвертируем в int
        row.append(action)
        row.append(value)
        writer.writerow(row)