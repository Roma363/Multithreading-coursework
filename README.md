# Multithreading Search Engine with LLM Query Expansion (C++20)

Багатопотокова пошукова система на **C++20** із паралельною побудовою інвертованого індексу, ранжуванням **Okapi BM25**, **REST API + WebSocket-стрімінгом** (Boost.Beast) та семантичним розширенням запитів через **Ollama** (`qwen2.5:0.5b`) із синхронізованою FIFO-чергою.

---

## Архітектура та власні паралельні компоненти

Система побудована без сторонніх фреймворків для пулів потоків або конкурентних структур даних — усі ключові багатопотокові примітиви реалізовані власноруч і перевірені під **ThreadSanitizer (`-fsanitize=thread`)**:

1. **`core::ThreadPool`** ([`include/core/thread_pool.hpp`](include/core/thread_pool.hpp)) — власний пул потоків на `std::thread`, `std::mutex`, `std::condition_variable`, `std::queue<std::function<void()>>` із поверненням `std::future<T>` і бар'єром `wait_all()`. Використовується окремо для:
   - динамічної паралельної індексації (`threads = 1..128`);
   - обробки HTTP REST-запитів;
   - обслуговування довготривалих WebSocket-з'єднань (щоб WS не блокували короткі REST-запити).
2. **`index::ConcurrentHashMap<K, V, NumShards=64>`** ([`include/index/concurrent_hash_map.hpp`](include/index/concurrent_hash_map.hpp)) — власна шардована хеш-таблиця (separate chaining) із 64 незалежними шардами, вирівняними по межі кеш-лінії (`alignas(64)`) для усунення *false sharing*, локальним `std::shared_mutex` на кожен шард та автоматичним локальним рехешуванням при `load_factor > 0.75`.
3. **`search::index::InvertedIndex`** ([`include/index/inverted_index.hpp`](include/index/inverted_index.hpp)) — паралельний білдер індексу з per-document локальною агрегацією (без блокувань під час токенізації), компактними постінгами `Posting { doc_id, tf, first_byte_offset }` (12 байтів), `O(1)` витягом сніпетів через `seekg` (без зберігання повних текстів у RAM), ранжуванням **Okapi BM25** ($k_1=1.2, b=0.75$) та атомарною підміною індексу (`copy-on-rebuild`) при переіндексації.
4. **`llm::OllamaQueue`** ([`include/llm/ollama_queue.hpp`](include/llm/ollama_queue.hpp)) — потокобезпечна FIFO-черга з одним виділеним worker-потоком (`max_in_flight == 1`), яка серіалізує запити на розширення до Ollama, захищаючи VRAM GPU та CPU від перевантаження під час сплесків трафіку.

---

## Швидкий старт (Docker Compose)

### 1. Базовий запуск (CPU, працює зі свіжого клону)

Базовий [`docker-compose.yml`](docker-compose.yml) не вимагає NVIDIA GPU і працює на будь-якому ПК:

```bash
docker compose up --build
```

Для запуску у фоновому режимі:

```bash
docker compose up -d --build
```

Послідовність автоматичного старту:
1. Запускається сервіс `ollama` (`ollama/ollama:latest`).
2. Одноразовий init-контейнер `ollama-init` автоматично завантажує модель `qwen2.5:0.5b` у volume `ollama_data` (при повторних запусках перевірка займає < 1 с).
3. Запускається `search-engine`, індексує датасет із `DATA_DIR` (за замовчуванням `/app/data/sample`) і відкриває порт `8080`.

Перевірка готовності:

```bash
curl -sf http://localhost:8080/api/health
# {"ollama":true,"status":"ok"}
```

Зупинка стеку:

```bash
docker compose down
```

### 2. Запуск із NVIDIA GPU (GPU override для Ollama)

Для апаратного прискорення LLM через NVIDIA Container Toolkit використовується окремий override-файл [`docker-compose.gpu.yml`](docker-compose.gpu.yml):

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

Перевірка, що модель вивантажена у VRAM GPU:

```bash
docker compose exec ollama ollama ps
# NAME            ID              SIZE      PROCESSOR    CONTEXT    RUNNER      UNTIL
# qwen2.5:0.5b    a8b0c5157701    483 MB    100% GPU     4096       llamacpp    ...
```

Зупинка GPU-стеку:

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml down
```

### Змінні середовища (`search-engine` / `docker-compose.yml`)

| Змінна | За замовчуванням (Compose) | За замовчуванням (локально) | Опис |
| :--- | :--- | :--- | :--- |
| `PORT` | `8080` | `8080` | TCP-порт HTTP/1.1 та WebSocket сервера |
| `DATA_DIR` | `/app/data/sample` | `./data/sample` | Директорія з `.txt` документами для індексації |
| `WEB_DIR` | `/app/web` | `./web` | Директорія статичних файлів Web UI |
| `INDEX_THREADS` | `4` | `4` | Кількість потоків для початкової індексації |
| `SERVER_THREADS` | `16` | `16` | Кількість worker-потоків HTTP/WS пулу |
| `OLLAMA_URL` | `http://ollama:11434` | `http://localhost:11434` | Базовий URL сервісу Ollama |
| `OLLAMA_MODEL` | `qwen2.5:0.5b` | `qwen2.5:0.5b` | Назва моделі Ollama для query expansion |
| `OLLAMA_TIMEOUT_MS` | `15000` | `15000` | Таймаут HTTP-запиту до Ollama (мс) |

---

## Локальне збирання (CMake C++20) та тестування

### Залежності (Ubuntu 24.04)

```bash
sudo apt-get update && sudo apt-get install -y \
  build-essential cmake libboost-dev libboost-system-dev \
  nlohmann-json3-dev libcurl4-openssl-dev libgtest-dev clang-format
```

### Збірка Release та запуск тестів

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Після збірки доступні бінарники:
- `./build/search_server` — HTTP/WebSocket пошуковий сервер;
- `./build/search` (також копіюється в `./search`) — CLI-клієнт.

### Збірка з ThreadSanitizer (TSan)

```bash
cmake -B build-tsan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DENABLE_TSAN=ON
cmake --build build-tsan -j
ctest --test-dir build-tsan --output-on-failure
```

### Перевірка форматування коду

```bash
find include src tests -name '*.hpp' -o -name '*.cpp' | xargs clang-format --dry-run --Werror
```

---

## Специфікація REST API та WebSocket

Усі REST-ендпоінти приймають та повертають `Content-Type: application/json` і підтримують CORS (`Access-Control-Allow-Origin: *`).

### 1. `GET /api/health`

Перевірка стану сервера та доступності Ollama (`/api/tags`).

- **Відповідь `200 OK`:**
  ```json
  {
    "status": "ok",
    "ollama": true
  }
  ```
  - `status` (`string`): `"ok"`
  - `ollama` (`boolean`): `true`, якщо Ollama відповідає, інакше `false`

### 2. `GET /api/stats`

Поточна статистика активного snapshot індексу.

- **Відповідь `200 OK`:**
  ```json
  {
    "documents": 10000,
    "index_build_time_ms": 1777.29,
    "threads_used": 16
  }
  ```
  - `documents` (`integer`): кількість проіндексованих `.txt` документів
  - `index_build_time_ms` (`number`): час побудови поточного індексу в мілісекундах
  - `threads_used` (`integer`): кількість потоків, використана для побудови індексу

### 3. `POST /api/index`

Повна паралельна переіндексація `DATA_DIR` із заданою кількістю потоків та атомарною підміною індексу (`copy-on-rebuild`).

- **Тіло запиту:**
  ```json
  {
    "threads": 8
  }
  ```
  - `threads` (`integer`, обов'язковий): ціле число в діапазоні `[1, 128]`
- **Відповідь `200 OK`:**
  ```json
  {
    "status": "ok",
    "documents_indexed": 10000,
    "time_ms": 2376.11
  }
  ```
  - `status` (`string`): `"ok"`
  - `documents_indexed` (`integer`): кількість проіндексованих документів
  - `time_ms` (`number`): час побудови індексу в мілісекундах
- **Помилки:** `400 Bad Request` (невалідний JSON або `threads` поза `[1, 128]`), `500 Internal Server Error`.

### 4. `POST /api/search`

Швидкий пошук за ключовими словами (Okapi BM25) без звернення до LLM.

- **Тіло запиту:**
  ```json
  {
    "query": "multithreading mutex lock",
    "mode": "keyword",
    "limit": 10
  }
  ```
  - `query` (`string`, обов'язковий): пошуковий запит
  - `mode` (`string`, опціональний, за замовчуванням `"keyword"`): підтримується `"keyword"`
  - `limit` (`integer`, опціональний, за замовчуванням `10`): максимум результатів, діапазон `[1, 100]`
- **Відповідь `200 OK`:**
  ```json
  {
    "results": [
      {
        "doc_id": "doc_05176.txt",
        "score": 0.835,
        "snippet": "...mutex and lock contention in sharded..."
      }
    ],
    "time_ms": 3.56
  }
  ```
  - `results` (`array` об'єктів):
    - `doc_id` (`string`): відносний шлях/ім'я `.txt` файлу в `DATA_DIR`
    - `score` (`number`): нормалізований бал релевантності BM25 у `(0, 1]`
    - `snippet` (`string`): контекстний фрагмент (~220 байтів), витягнутий через `seekg`
  - `time_ms` (`number`): час виконання пошуку в мілісекундах

### Формат помилок REST API

Для `400 Bad Request`, `404 Not Found`, `405 Method Not Allowed`, `500 Internal Server Error`:

```json
{
  "error": "Field 'threads' must be in range [1, 128]"
}
```

### Статичні файли Web UI

- `GET /` → `web/index.html`
- `GET /style.css` → `web/style.css`
- `GET /app.js` → `web/app.js`
- Захист від path traversal (`..`, `\`, перевірка канонічного префіксу).

---

### 5. WebSocket `/ws/search`

3-етапний потоковий пошуковий пайплайн із розширенням запиту через `OllamaQueue`.

- **Вхідний JSON-фрейм від клієнта:**
  ```json
  {
    "query": "multithreading mutex lock",
    "limit": 10
  }
  ```
  - `query` (`string`, обов'язковий)
  - `limit` (`integer`, опціональний, за замовчуванням `10`, діапазон `[1, 100]`)

- **Вихідні JSON-фрейми від сервера (строго в такому порядку):**
  1. **Етап 1 — `query_expansion`** (виконується через серійну `OllamaQueue`; у разі недоступності Ollama безпечно повертає токени оригінального запиту):
     ```json
     {
       "stage": "query_expansion",
       "data": {
         "original": "multithreading mutex lock",
         "expanded_terms": ["threading", "parallelism", "concurrency"]
       }
     }
     ```
  2. **Етап 2 — `keyword_search`** (зважений BM25 пошук: оригінальні терми з вагою `1.0`, розширені — з вагою `0.45`):
     ```json
     {
       "stage": "keyword_search",
       "data": {
         "results": [
           {
             "doc_id": "doc_00376.txt",
             "score": 0.86,
             "snippet": "..."
           }
         ],
         "time_ms": 4.12
       }
     }
     ```
  3. **Етап 3 — `done`:**
     ```json
     {
       "stage": "done"
     }
     ```
- **Повідомлення про помилку валідації в WS:**
  ```json
  {
    "stage": "error",
    "error": "Field 'query' must be a string"
  }
  ```

---

## Датасет: формат, шлях та генерація

Система індексує будь-які `.txt` файли у директорії `DATA_DIR` (рекурсивно, з UTF-8/ASCII текстом).

- **`data/sample/`** — 60 англомовних технічних `.txt` документів (~150 КБ), закомічених у Git для миттєвого запуску.
- **`data/large/`** — директорія для великого бенчмарк-датасету (**виключена з Git та Docker build context** через `.gitignore` і `.dockerignore`).

### Генерація датасету ≥ 1 ГБ та ≥ 10 000 документів

```bash
python3 scripts/generate_dataset.py --docs 10000 --target-gb 1.2 --output data/large --seed 42
```

Скрипт використовує `multiprocessing` (генерує 10 000 файлів загальним обсягом 1.203 ГБ приблизно за 3–5 секунд) із Zipf-подібним розподілом слів за 8 технічними доменами.

---

## Використання CLI (`./search`) та Web UI

### CLI-клієнт `./search`

```bash
# Базовий REST-пошук (режим keyword за замовчуванням)
./build/search "thread pool concurrency"

# Пошук через WebSocket із LLM Query Expansion у реальному часі
./build/search --mode ws "distributed consensus"

# Додаткові опції
./build/search --url http://localhost:8080 --mode ws --limit 5 --json "inverted index"
./build/search --help
```

Підтримувані прапорці:
- `--url <URL>` (або змінна середовища `SEARCH_URL`, за замовчуванням `http://localhost:8080`)
- `--mode <keyword|ws>` (за замовчуванням `keyword`)
- `--limit <1..100>` (за замовчуванням `10`)
- `--json` (вивід сирого JSON)
- `-h, --help`

### Web UI

Відкрийте у браузері `http://localhost:8080`:
- перемикач режимів **WebSocket + LLM Expansion** / **REST Keyword**;
- візуалізація 3 етапів WS-пайплайну та бейджів `expanded_terms`;
- панель стану Ollama, статистики індексу й форма переіндексації (`threads`).

---

## Бенчмарки та результати масштабованості

### Відтворення бенчмарків

```bash
# 1. Згенерувати датасет (1.2 ГБ, 10 000 файлів)
python3 scripts/generate_dataset.py --docs 10000 --target-gb 1.2 --output data/large --seed 42

# 2. Запустити стек на великому датасеті (GPU або CPU)
DATA_DIR=/app/data/large INDEX_THREADS=8 docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --wait

# 3. Встановити Python-залежності та запустити оркестратор бенчмарків
python3 -m venv .venv
.venv/bin/pip install -r scripts/requirements.txt
.venv/bin/python scripts/run_benchmarks.py --url http://localhost:8080 --dataset-dir data/large
```

### Ключові результати (10 000 документів, 1.203 ГБ, Intel Core i7-12650H + RTX 3050)

- **Побудова індексу (`POST /api/index`):**
  - `1 потік`: **15 098.72 мс** (1.00x, 662.3 docs/s)
  - `4 потоки`: **4 170.94 мс** (3.62x, 2 397.5 docs/s)
  - `8 потоків`: **2 376.11 мс** (6.35x, 4 208.6 docs/s)
  - `16 потоків`: **1 777.29 мс** (**8.49x прискорення**, 5 626.5 docs/s, 645.5 MiB/s)
- **Пропускна здатність (`POST /api/search`):** пікова **509.8 req/s** (8 одночасних клієнтів, p50 = 13.55 мс), стабільні ~475–487 req/s при 16–64 клієнтах.
- **Серіалізація `OllamaQueue` (`WS /ws/search`):** на RTX 3050 (`100% GPU` у `ollama ps`) пропускна здатність тримається на рівні **~6.6–7.0 req/s** незалежно від кількості WS-клієнтів, а середня затримка масштабується лінійно з довжиною черги.

Детальні таблиці, графіки та аналіз вузьких місць наведено в [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).
