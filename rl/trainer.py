import sys
import os
import pickle
from datetime import datetime

# Добавляем корень проекта в путь, чтобы работали импорты
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rl.environment import AtariGoEnv
from rl.agent import QLearningAgent
from rl.minimax import MinimaxAgent


def save_checkpoint(agent, episode, wins, losses, draws, checkpoint_dir):
    """Сохраняет чекпоинт с полным состоянием агента."""
    os.makedirs(checkpoint_dir, exist_ok=True)

    checkpoint = {
        'episode': episode,
        'wins': wins,
        'losses': losses,
        'draws': draws,
        'alpha': agent.alpha,
        'gamma': agent.gamma,
        'epsilon': agent.epsilon,
        'epsilon_decay': agent.epsilon_decay,
        'min_epsilon': agent.min_epsilon,
        'q_table': agent.q_table,
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    filepath = os.path.join(checkpoint_dir, f'checkpoint_ep{episode}.pkl')
    with open(filepath, 'wb') as f:
        pickle.dump(checkpoint, f)

    # Также сохраняем основную q_table.pkl для игры
    data_path = os.path.join(os.path.dirname(__file__), 'data')
    os.makedirs(data_path, exist_ok=True)
    q_table_path = os.path.join(data_path, 'q_table.pkl')
    agent.save_q_table(q_table_path)

    print(f"💾 Чекпоинт сохранен: {filepath}")


def load_latest_checkpoint(agent, checkpoint_dir):
    """Загружает последний доступный чекпоинт."""
    if not os.path.exists(checkpoint_dir):
        print("📁 Папка чекпоинтов не найдена. Начинаем с нуля.")
        return 0, 0, 0, 0

    # Ищем все чекпоинты
    checkpoints = [f for f in os.listdir(checkpoint_dir) if f.startswith('checkpoint_ep') and f.endswith('.pkl')]

    if not checkpoints:
        print("📁 Чекпоинты не найдены. Начинаем с нуля.")
        return 0, 0, 0, 0

    # Сортируем по номеру эпизода
    checkpoints.sort(key=lambda x: int(x.split('_ep')[1].split('.pkl')[0]))
    latest_checkpoint = checkpoints[-1]

    filepath = os.path.join(checkpoint_dir, latest_checkpoint)

    try:
        with open(filepath, 'rb') as f:
            checkpoint = pickle.load(f)

        agent.q_table = checkpoint['q_table']
        agent.alpha = checkpoint['alpha']
        agent.gamma = checkpoint['gamma']
        agent.epsilon = checkpoint['epsilon']
        agent.epsilon_decay = checkpoint['epsilon_decay']
        agent.min_epsilon = checkpoint['min_epsilon']

        start_episode = checkpoint['episode']
        wins = checkpoint['wins']
        losses = checkpoint['losses']
        draws = checkpoint['draws']

        print(f"✅ Чекпоинт загружен: {filepath}")
        print(f"   Эпизод: {start_episode}, Wins: {wins}, Losses: {losses}")
        print(f"   Размер Q-таблицы: {len(agent.q_table)} записей")
        print(f"   Epsilon: {agent.epsilon:.4f}")

        return start_episode, wins, losses, draws

    except Exception as e:
        print(f"❌ Ошибка при загрузке чекпоинта: {e}")
        print("   Начинаем с нуля.")
        return 0, 0, 0, 0


def train_agent(episodes=4000, board_size=5, checkpoint_every=500, load_checkpoint=True):
    """
    Обучение агента с поддержкой чекпоинтов.

    Args:
        episodes: Общее количество эпизодов
        board_size: Размер доски
        checkpoint_every: Сохранять чекпоинт каждые N эпизодов
        load_checkpoint: Загружать ли последний чекпоинт при старте
    """
    env = AtariGoEnv(size=board_size)

    # Параметры Q-learning
    agent = QLearningAgent(
        alpha=0.5,
        gamma=0.95,
        epsilon=1.0,  # Полное исследование в начале
        epsilon_decay=0.95,  # Плавное затухание
        min_epsilon=0.05  # Всегда немного случайности
    )

    # Противник - Minimax (глубина 1 для скорости)
    minimax_opponent = MinimaxAgent(color='white', depth=1)

    # Папка для чекпоинтов
    checkpoint_dir = os.path.join(os.path.dirname(__file__), 'checkpoints')

    # Загружаем чекпоинт если есть
    start_episode = 0
    wins = 0
    losses = 0
    draws = 0

    if load_checkpoint:
        start_episode, wins, losses, draws = load_latest_checkpoint(agent, checkpoint_dir)

    print(f"\n🎮 Начало обучения: {episodes} партий (Board: {board_size}x{board_size})")
    if start_episode > 0:
        print(f"   Продолжаем с эпизода {start_episode}\n")
    else:
        print()

    # Основной цикл обучения
    for episode in range(start_episode, episodes):
        state = env.reset()
        done = False

        while not done:
            # Ход Q-Learning (Черные)
            valid_actions = env.get_valid_actions()
            if not valid_actions:
                break

            action = agent.choose_action(state, valid_actions, train=True)
            next_state, reward, done, _ = env.step(action)

            next_valid_actions = env.get_valid_actions()
            agent.learn(state, action, reward, next_state, next_valid_actions, done)
            state = next_state

            if done:
                break

            # Ход Minimax (Белые)
            minimax_action = minimax_opponent.choose_action(env)
            if minimax_action is None:
                break

            next_state, reward, done, _ = env.step(minimax_action)
            state = next_state

        # Итоги партии
        winner = env.game.check_winner()
        if winner == "Black":
            wins += 1
        elif winner == "White":
            losses += 1
        else:
            draws += 1

        agent.decay_epsilon()

        # Вывод прогресса
        if episode > 0 and episode % 100 == 0:
            win_rate = (wins / (episode + 1)) * 100
            print(f"Эпизод {episode}/{episodes} | Wins: {wins} | Losses: {losses} | "
                  f"Draws: {draws} | Win Rate: {win_rate:.1f}% | Epsilon: {agent.epsilon:.3f}")

        # Сохранение чекпоинта
        if (episode + 1) % checkpoint_every == 0:
            print(f"\n📊 Промежуточная статистика:")
            total = wins + losses + draws
            print(f"   Всего партий: {total}")
            print(f"   Победы: {wins} ({wins/total*100:.1f}%)")
            print(f"   Поражения: {losses} ({losses/total*100:.1f}%)")
            print(f"   Ничьи: {draws} ({draws/total*100:.1f}%)")
            print(f"   Размер Q-таблицы: {len(agent.q_table)} записей\n")

            save_checkpoint(agent, episode + 1, wins, losses, draws, checkpoint_dir)
            print()

    # Финальная статистика
    print("\n" + "="*60)
    print("=== ОБУЧЕНИЕ ЗАВЕРШЕНО ===")
    print("="*60)
    total = wins + losses + draws
    print(f"Итого за {total} партий:")
    print(f"Победы: {wins} ({wins/total*100:.1f}%)")
    print(f"Поражения: {losses} ({losses/total*100:.1f}%)")
    print(f"Ничьи: {draws} ({draws/total*100:.1f}%)")
    print(f"Размер Q-таблицы: {len(agent.q_table)} записей")
    print("="*60)

    # Финальное сохранение
    save_checkpoint(agent, episodes, wins, losses, draws, checkpoint_dir)

    show_training_summary(
        episodes=episodes,
        wins=wins,
        losses=losses,
        draws=draws,
        q_table_path='rl/data/q_table.pkl'
    )
    return agent


def evaluate_agent(agent_path=None, test_episodes=100, board_size=5):
    """
    Тестирование обученного агента против Minimax.

    Args:
        agent_path: Путь к файлу q_table.pkl или чекпоинту
        test_episodes: Количество тестовых партий
        board_size: Размер доски
    """
    print("\n" + "="*60)
    print("=== ТЕСТИРОВАНИЕ АГЕНТА ===")
    print("="*60)

    env = AtariGoEnv(size=board_size)

    # Загружаем агента
    agent = QLearningAgent(
        alpha=0.5,
        gamma=0.95,
        epsilon=0.0,  # В режиме тестирования epsilon=0 (только лучшие ходы)
        epsilon_decay=0.995,
        min_epsilon=0.0
    )

    if agent_path is None:
        agent_path = os.path.join(os.path.dirname(__file__), 'data', 'q_table.pkl')

    if os.path.exists(agent_path):
        if agent_path.endswith('.pkl'):
            # Проверяем, это чекпоинт или просто q_table
            try:
                with open(agent_path, 'rb') as f:
                    data = pickle.load(f)

                if isinstance(data, dict) and 'q_table' in data:
                    # Это чекпоинт
                    agent.q_table = data['q_table']
                    print(f"✅ Загружен чекпоинт: {agent_path}")
                else:
                    # Это просто q_table
                    agent.q_table = data
                    print(f"✅ Загружена Q-таблица: {agent_path}")
            except:
                print(f"❌ Ошибка загрузки файла: {agent_path}")
                return
    else:
        print(f"❌ Файл не найден: {agent_path}")
        return

    print(f"   Размер Q-таблицы: {len(agent.q_table)} записей\n")

    # Противник
    minimax_opponent = MinimaxAgent(color='white', depth=1)

    agent_wins = 0
    minimax_wins = 0
    draws = 0

    for episode in range(test_episodes):
        state = env.reset()
        done = False

        while not done:
            # Ход агента (Черные)
            valid_actions = env.get_valid_actions()
            if not valid_actions:
                break

            action = agent.choose_action(state, valid_actions, train=False)
            if action is None:
                break

            next_state, reward, done, _ = env.step(action)
            state = next_state

            if done:
                break

            # Ход Minimax (Белые)
            minimax_action = minimax_opponent.choose_action(env)
            if minimax_action is None:
                break

            next_state, reward, done, _ = env.step(minimax_action)
            state = next_state

        # Итоги партии
        winner = env.game.check_winner()
        if winner == "Black":
            agent_wins += 1
        elif winner == "White":
            minimax_wins += 1
        else:
            draws += 1

        # Прогресс
        if (episode + 1) % 20 == 0:
            print(f"Тест {episode + 1}/{test_episodes} | "
                  f"Agent: {agent_wins} | Minimax: {minimax_wins} | Draws: {draws}")

    # Итоговая статистика
    print("\n" + "="*60)
    print("=== РЕЗУЛЬТАТЫ ТЕСТИРОВАНИЯ ===")
    print("="*60)
    total = agent_wins + minimax_wins + draws
    print(f"Всего партий: {total}")
    print(f"Победы агента: {agent_wins} ({agent_wins/total*100:.1f}%)")
    print(f"Победы Minimax: {minimax_wins} ({minimax_wins/total*100:.1f}%)")
    print(f"Ничьи: {draws} ({draws/total*100:.1f}%)")
    print("="*60)

    if agent_wins > minimax_wins:
        print("🏆 Агент выигрывает у Minimax!")
    elif agent_wins < minimax_wins:
        print("📉 Minimax сильнее агента. Требуется дополнительное обучение.")
    else:
        print("⚖️ Паритет сил.")
    print("="*60)


def show_training_summary(episodes, wins, losses, draws, q_table_path):
    """Показывает окно с результатами обучения."""
    import tkinter as tk
    from tkinter import font

    # Создаем окно
    root = tk.Tk()
    root.title("Обучение завершено")
    root.geometry("500x300")
    root.resizable(False, False)

    # Центрируем окно
    root.update_idletasks()
    x = (root.winfo_screenwidth() - 500) // 2
    y = (root.winfo_screenheight() - 300) // 2
    root.geometry(f"500x300+{x}+{y}")

    # Заголовок
    title_font = font.Font(family="Arial", size=20, weight="bold")
    title = tk.Label(root, text="Обучение завершено", font=title_font)
    title.pack(pady=30)

    # Информация об обучении
    info_font = font.Font(family="Arial", size=12)

    tk.Label(root, text=f"Эпизодов выполнено: {episodes}", font=info_font).pack(pady=5)

    win_rate = (wins / episodes * 100) if episodes > 0 else 0
    tk.Label(root, text=f"W/L/D: {wins}/{losses}/{draws}", font=info_font).pack(pady=5)
    tk.Label(root, text=f"Win Rate: {win_rate:.1f}%", font=info_font).pack(pady=5)

    tk.Label(root, text=f"Сохранено: {q_table_path}", font=info_font).pack(pady=15)

    # Кнопка закрытия
    btn_font = font.Font(family="Arial", size=11)
    close_btn = tk.Button(root, text="Закрыть", font=btn_font,
                          command=root.destroy, width=15)
    close_btn.pack(pady=20)

    # Ждем закрытия окна
    root.mainloop()

if __name__ == "__main__":
    # === ЦИКЛ 1: 500 игр ===
    print("\n" + "="*60)
    print("ЦИКЛ 1: 500 игр")
    print("="*60)
    trained_agent = train_agent(
        episodes=500,
        board_size=5,
        checkpoint_every=100,
        load_checkpoint=False  # Начинаем с нуля
    )

    # === ЦИКЛ 2: еще 500 игр (всего 1000) ===
    print("\n" + "="*60)
    print("ЦИКЛ 2: 1000 игр (продолжаем)")
    print("="*60)
    trained_agent = train_agent(
        episodes=1000,
        board_size=5,
        checkpoint_every=100,
        load_checkpoint=True  # Загружаем предыдущий чекпоинт!
    )

    # === ЦИКЛ 3: еще 500 игр (всего 1500) ===
    print("\n" + "="*60)
    print("ЦИКЛ 3: 1500 игр (продолжаем)")
    print("="*60)
    trained_agent = train_agent(
        episodes=1500,
        board_size=5,
        checkpoint_every=100,
        load_checkpoint=True  # Загружаем предыдущий чекпоинт!
    )

    # Финальное тестирование
    #evaluate_agent(
    #    test_episodes=100,
    #    board_size=5
    #)