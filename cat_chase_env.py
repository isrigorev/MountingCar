import gymnasium as gym
import numpy as np
import torch
import random
import matplotlib.pyplot as plt

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

class CatChaseEnv(gym.Env):
    def __init__(self):
        super().__init__()
        #Действия: 0-сидеть, 1-двигаться влево, 2-двигаться вправо
        self.action_space=gym.spaces.Discrete(3)
        #Пространство наблюдений: положение кота на линейной шкале от 0 до 100
        self.observation_space=gym.spaces.Box(low=0, high=100, shape=(1,), dtype=np.float32)
        self.state = None
    
    def reset(self):
        #Начальное положение кота по центру (50)
        self.state = np.array([50.0])
        return self.state, {}
    
    def step(self, action):
        if action == 1:
            self.state[0] -= 5
        elif action == 2:
            self.state[0] += 5
        #Чем ближе кот к позиции 80 (лазерная точка), тем выше награда
        reward = -abs(self.state[0] - 80)
        #Эпизод завершается, если кот уходит за пределы диапазона [0,100]
        terminated = bool(self.state[0] <=0 or self.state[0] >= 100)
        truncated = False
        info = {}
        return self.state, reward, terminated, truncated, info


class ActorCritic(torch.nn.Module):
    def __init__(self, state_dim, action_dim, hidden_size=128):
        super().__init__()
        #Полносвязный слой для первичной обработки состояния
        self.fc1 = torch.nn.Linear(state_dim, hidden_size)
        #BatchNorm для ускорения сходимости
        self.bn1 = torch.nn.LayerNorm(hidden_size)
        #Actor - для вероятности действий, critic - для оценки состояний
        self.actor = torch.nn.Linear(hidden_size, action_dim)
        self.critic = torch.nn.Linear(hidden_size, 1)
        self.relu = torch.nn.ReLU()

    def forward(self, x):
        #Пропускаем вход через fc1, BatchNorm и активацию ReLU
        x = self.relu(self.bn1(self.fc1(x)))
        policy_logits = self.actor(x)
        state_value = self.critic(x)
        return policy_logits, state_value

    def act(self, state):
        #Преобразуем входное состояние в тензор и вычисляем логиты
        state_tensor = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
        logits, _ = self.forward(state_tensor)
        #probs = torch.softmax(logits, dim=-1)
        #Создаем категориальное распределение и семплируем действие
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        return action.item(), dist.log_prob(action)

class Memory:
    def __init__(self):
        self.clear()
    def store(self, state, action, log_prob, reward, terminated):
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.dones.append(terminated)
    
    def clear(self):
        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.dones = []
    
def compute_returns(rewards, dones, gamma = 0.99):
    returns=[]
    R = 0
    for reward, done in zip(reversed(rewards), reversed(dones)):
        if (done):
            R = 0
        R = reward + gamma * R
        returns.insert(0, R)
    return returns

def compute_advantages(returns, values):
    #Преимущество - накопленная награда минус оценка состояния
    advantages = np.array(returns) - np.array(values)
    return advantages
        
def ppo_loss(policy, states, actions, old_log_probs, advantages, clip_epsilon=0.2):
    states_tensor = torch.FloatTensor(states)
    actions_tensor = torch.LongTensor(actions)
    old_log_probs_tensor = torch.stack(old_log_probs).reshape(-1).detach()
    advantages_tensor = torch.FloatTensor(advantages)
    
    #Получаем новые логиты
    logits, _ = policy(states_tensor)
    dist = torch.distributions.Categorical(logits=logits)
    #Вычисляем новые log_prob для каждого действия
    new_log_probs = dist.log_prob(actions_tensor)
    #Вычисляем отношение вероятностей
    ratio = torch.exp(new_log_probs - old_log_probs_tensor)
    clipped_ratio = torch.clamp(ratio, 1-clip_epsilon, 1+clip_epsilon)
    loss = -torch.min(ratio * advantages_tensor, clipped_ratio * advantages_tensor).mean()
    return loss

def train_ppo(env_name='CatChaseEnv', num_episodes=1000, update_timestep=2000,
              clip_epsilon=0.2, epochs=4, gamma=0.99, lr=3e-4):
    # Создаем кастомную среду с котиками
    env = CatChaseEnv()
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    policy = ActorCritic(state_dim, action_dim)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    memory = Memory()
    
    timestep = 0
    episode_rewards = []
    
    try:
        for episode in range(num_episodes):
            state, _ = env.reset()
            episode_reward = 0
            
            while True:
                # Получаем действие и log_prob из модели
                action, log_prob = policy.act(state)
                next_state, reward, done, _, _ = env.step(action)
                
                # Сохраняем опыт в буфер
                memory.store(state, action, log_prob, reward, done)
                timestep += 1
                episode_reward += reward
                state = next_state
                
                # Если накопили достаточное количество шагов, обновляем политику
                if timestep % update_timestep == 0:
                    returns = compute_returns(memory.rewards, memory.dones, gamma)
                    
                    # Получаем оценки ценности для всех состояний
                    states_tensor = torch.FloatTensor(memory.states)
                    with torch.no_grad():
                        _, values = policy(states_tensor)
                    values = values.numpy().squeeze()
                    
                    advantages = compute_advantages(returns, values)
                    # Нормализация преимуществ для стабильности обучения
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                    
                    # Обновляем политику в течение нескольких эпох
                    for _ in range(epochs):
                        loss = ppo_loss(policy, memory.states, memory.actions, memory.log_probs, advantages, clip_epsilon)
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                    
                    memory.clear()
                
                if done:
                    episode_rewards.append(episode_reward)
                    print(f"Эпизод {episode+1}/{num_episodes} завершен, награда: {episode_reward:.2f}")
                    break

    except KeyboardInterrupt:
        print("Обучение прервано пользователем!")
    except Exception as e:
        print("Произошла ошибка в обучении:", e)
    finally:
        env.close()
    
    return policy, episode_rewards

def evaluate(policy, num_episodes: int = 20):
    """Оценивает политику без исследования: действия берём жадно (argmax)."""
    env = CatChaseEnv()
    was_training = policy.training
    policy.eval()

    ep_rewards = []
    for _ in range(num_episodes):
        state, _ = env.reset()
        ep_reward = 0.0
        done = False
        with torch.no_grad():
            while not done:
                # Жадное действие — детерминированное, без сэмплирования
                state_tensor = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
                logits, _ = policy(state_tensor)
                action = int(torch.argmax(logits, dim=-1).item())

                state, reward, terminated, truncated, _ = env.step(action)
                ep_reward += reward
                done = terminated or truncated
        ep_rewards.append(ep_reward)

    if was_training:
        policy.train()
    return float(np.mean(ep_rewards)), float(np.std(ep_rewards))


def main():
    # --- 1. Обучение ---
    print("=" * 60)
    print("Запуск обучения PPO на CatChaseEnv")
    print("=" * 60)

    policy, episode_rewards = train_ppo(
        num_episodes=300,       # меньше 1000, чтобы быстро прогнать проверку
        update_timestep=200,    # обновляемся чаще — буфер успевает набраться
        clip_epsilon=0.2,
        epochs=4,
        gamma=0.99,
        lr=3e-4,
    )

    # --- 2. Кривая обучения ---
    if episode_rewards:
        plt.figure(figsize=(10, 4))
        plt.plot(episode_rewards, label="reward per episode")
        # Скользящее среднее, чтобы видеть тренд
        window = min(20, len(episode_rewards))
        if window > 1:
            ma = np.convolve(episode_rewards, np.ones(window) / window, mode="valid")
            plt.plot(range(window - 1, len(episode_rewards)), ma, label=f"MA({window})")
        plt.xlabel("episode")
        plt.ylabel("episode reward")
        plt.title("PPO на CatChaseEnv")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig("ppo_cat_chase_curve.png")
        plt.show()

    # --- 3. Оценка обученной политики ---
    print("\n" + "=" * 60)
    print("Оценка обученной политики (жадный выбор действий)")
    print("=" * 60)
    mean_r, std_r = evaluate(policy, num_episodes=20)
    print(f"Средняя награда за эпизод: {mean_r:.2f} ± {std_r:.2f}")

    # --- 4. Проверка «наивного» поведения для сравнения ---
    # Поскольку reward = -|x - 80|, оптимальная награда за эпизод — около нуля
    # (кот доходит до 80 и стоит там). Если mean_r сильно ниже — обучение ещё не сошлось.
    print(f"(оптимальная награда близка к 0, т.к. reward = -|x-80|)")

    # --- 5. Сохранение модели ---
    torch.save(policy.state_dict(), "cat_chase_ppo.pt")
    print("\nМодель сохранена в cat_chase_ppo.pt")


if __name__ == "__main__":
    main()