# План реалізації курсової роботи: Багатопотокова пошукова система з LLM Query Expansion (C++20)

> **Статус:** Архітектурне планування (етап підготовки)  
> **Цільове середовище:** Ubuntu 24.04 (WSL2), `g++ 13.3` (C++20), `CMake 3.28+`, `Docker` + `Docker Compose`, `NVIDIA GeForce RTX 3050 Laptop GPU (4 GiB)` / CPU fallback, `Intel Core i7-12650H (16 логічних потоків)`, ~`9.7 GiB RAM` у WSL2.  
> **Репозиторій:** `https://github.com/Roma363/Multithreading-coursework.git`

---

## 1. Архітектура системи та структура каталогів

### 1.1. Високорівнева архітектура

```text
                    +-------------------------------------------+
                    |                Клієнти                    |
                    |  1) CLI: ./search "query" (REST / WS)     |
                    |  2) Web UI: HTML/CSS/JS (GET / + WS)      |
                    +---------------------+---------------------+
                                          | HTTP/1.1 & WebSocket (:8080)
                                          v
+-------------------------------------------------------------------------------+
|                       C++20 Search Engine (search_server)                     |
|                                                                               |
|  +-------------------------------------------------------------------------+  |
|  | Boost.Beast TCP Acceptor -> Custom Request ThreadPool (worker threads)  |  |
|  |  REST: /api/health, /api/index, /api/search, /api/stats, static Web UI  |  |
|  |  WebSocket: /ws/search (3-етапний пайплайн у реальному часі)            |  |
|  +---------------+-------------------------------------+-------------------+  |
|                  |                                     |                      |
|                  v                                     v                      |
|  +-------------------------------+     +-----------------------------------+  |
|  |   Atomic Index Snapshot Ptr   |     |    Custom OllamaQueue (FIFO)      |  |
|  | std::shared_ptr<InvertedIndex>|     | std::mutex + std::condition_var   |  |
|  +---------------+---------------+     | 1 виділений consumer-потік        |  |
|                  |                     +-----------------+-----------------+  |
|                  v                                       | HTTP POST          |
|  +-------------------------------+                       | (строго 1 запит    |
|  |    InvertedIndex Engine       |                       |  одночасно)        |
|  | - Custom Sharded HashMap      |                       v                    |
|  |   (64 шарди, alignas(64),     |     +-----------------------------------+  |
|  |    std::shared_mutex/шард)    |     |     Ollama Service (:11434)       |  |
|  | - DocumentStore (шляхи, len)  |     |  POST /api/generate (qwen2.5:0.5b)|  |
|  | - Custom Indexing ThreadPool  |     |  CPU (default) або NVIDIA GPU     |  |
|  |   (динамічний threads=1..N)   |     +-----------------------------------+  |
|  +---------------+---------------+                                            |
|                  | читання .txt + O(1) seek для сніпетів                      |
+------------------|------------------------------------------------------------+
                   v
      +-------------------------+
      |   Dataset (/app/data)   |
      | - data/sample/ (у Git)  |
      | - data/large/ (1–2 ГБ)  |
      +-------------------------+
```

### 1.2. Ключові архітектурні принципи
1. **Чіткий поділ пулів потоків:**
   - **Indexing `ThreadPool` (динамічний):** створюється під час `POST /api/index` із точною кількістю потоків `threads`, переданою в запиті. Це забезпечує чесні заміри масштабованості індексації для `1..N` потоків.
   - **Request `ThreadPool` (постійний):** обробляє вхідні HTTP-запити паралельно. Довготривалі WebSocket-з'єднання обслуговуються окремим виділеним пулом (`ws_pool_`), щоб відкриті WS-сесії не блокували короткі REST-запити під навантаженням.
2. **Атомарна підміна індексу (`copy-on-rebuild`):** під час виклику `POST /api/index` новий екземпляр `InvertedIndex` будується паралельно, після чого вказівник `std::shared_ptr<const InvertedIndex>` атомарно оновлюється під коротким `std::unique_lock` на `index_ptr_mutex_`. Активні пошукові запити ніколи не бачать частково побудований індекс і не конфліктують із переіндексацією.
3. **Ощадливе використання RAM для датасету 1–2 ГБ (критично для 9.7 GiB у WSL2):**
   - Повні тексти всіх 10 000+ файлів **не** зберігаються в оперативній пам'яті.
   - `DocumentStore` зберігає лише компактні метадані: `uint32_t internal_id`, відносний `doc_id` (ім'я файлу), абсолютний шлях, кількість токенів `doc_len`.
   - Постинг-списки зберігають компактні структури `Posting { uint32_t doc_id; uint32_t tf; uint32_t first_byte_offset; }` (12 байтів на постинг). Для 1.2–1.5 ГБ тексту це займає ~200–350 МБ RAM замість кількох гігабайтів.
   - Сніпети формуються «на льоту» лише для `top-K` знайдених документів (за замовчуванням 10) через прямий `seekg(first_byte_offset)` і читання вікна ~220 байтів навколо першого збігу.
4. **Точний API-контракт:** усі REST-ендпоінти (`/api/health`, `/api/index`, `/api/search`, `/api/stats`) та 3-етапний WebSocket-протокол (`/ws/search`) суворо відповідають специфікації.

### 1.3. Структура каталогів проєкту

```text
Multithreading-coursework/
├── .clang-format                      # Єдиний стиль форматування C++20
├── .dockerignore                      # Виключення build/, data/large/, .git/ із Docker context
├── .gitignore                         # Виключення build/, build-tsan/, data/large/, *.o, тощо
├── CMakeLists.txt                     # Головна конфігурація CMake (C++20, TSan option, CTest)
├── Dockerfile                         # Multi-stage збірка (ubuntu:24.04 builder -> slim runtime)
├── docker-compose.yml                 # Базовий запуск ТІЛЬКИ на CPU (працює зі свіжого клону)
├── docker-compose.gpu.yml             # Окремий override для NVIDIA GPU (лише для сервісу ollama)
├── LICENSE
├── PLAN.md                            # Цей документ
├── README.md                          # Повна документація, API/WS спеки, інструкції запуску
├── include/
│   ├── core/
│   │   ├── config.hpp                 # Конфігурація сервера з env-змінних та CLI-аргументів
│   │   └── thread_pool.hpp            # Власний ThreadPool (std::thread, mutex, cv, future)
│   ├── index/
│   │   ├── concurrent_hash_map.hpp    # Власна потокобезпечна шардована хеш-таблиця
│   │   ├── document_store.hpp         # Реєстр документів (internal_id <-> doc_id, path, len)
│   │   ├── inverted_index.hpp         # Паралельний білдер індексу + BM25/TF-IDF пошук + сніпети
│   │   └── tokenizer.hpp              # Швидка ASCII/English токенізація та стоп-слова
│   ├── llm/
│   │   ├── llm_provider.hpp           # Інтерфейс ILlmProvider (для тестування та моків)
│   │   ├── ollama_client.hpp          # HTTP-клієнт до Ollama (/api/tags, /api/generate)
│   │   └── ollama_queue.hpp           # Власна потокобезпечна FIFO-черга до Ollama (1 worker)
│   └── server/
│       ├── api_handlers.hpp           # Обробники REST API (/api/health, /index, /search, /stats)
│       ├── http_server.hpp            # Boost.Beast HTTP/1.1 + WS сервер на власному ThreadPool
│       └── ws_session.hpp             # Обробник WS /ws/search (query_expansion -> search -> done)
├── src/
│   ├── core/
│   │   ├── config.cpp
│   │   └── thread_pool.cpp
│   ├── index/
│   │   ├── document_store.cpp
│   │   ├── inverted_index.cpp
│   │   └── tokenizer.cpp
│   ├── llm/
│   │   ├── ollama_client.cpp
│   │   └── ollama_queue.cpp
│   ├── server/
│   │   ├── api_handlers.cpp
│   │   ├── http_server.cpp
│   │   └── ws_session.cpp
│   ├── cli/
│   │   └── main.cpp                   # CLI-клієнт (збирається у виконуваний файл ./search)
│   └── main.cpp                       # Точка входу бекенд-сервера (search_server)
├── web/
│   ├── index.html                     # Мінімальний Web UI (пошук, етапи WS, статистика)
│   ├── style.css                      # Чистий сучасний стиль інтерфейсу
│   └── app.js                         # WebSocket-клієнт + REST-клієнт для візуалізації етапів
├── tests/
│   ├── test_thread_pool.cpp           # Unit + стрес-тести власного ThreadPool (TSan-ready)
│   ├── test_concurrent_hash_map.cpp   # Unit + R/W стрес-тести хеш-таблиці (TSan-ready)
│   ├── test_inverted_index.cpp        # Тести індексації, BM25/TF-IDF, сніпетів, переіндексації
│   ├── test_ollama_queue.cpp          # Доказ max_in_flight == 1, FIFO, таймаути (TSan-ready)
│   └── test_api_integration.py        # End-to-end тести REST API + WebSocket контракту
├── data/
│   ├── sample/                        # ~60 англомовних .txt файлів (~150 КБ) — комітиться у Git
│   └── large/                         # (у .gitignore) Генерується скриптом: 10 000+ файлів, 1–2 ГБ
├── scripts/
│   ├── requirements.txt               # matplotlib, requests, websockets, psutil
│   ├── generate_dataset.py            # Швидкий багатопроцесний генератор 1–2 ГБ (10 000+ .txt)
│   ├── benchmark_indexing.py          # Замір часу індексації vs threads (1..16) -> CSV + PNG
│   ├── benchmark_throughput.py        # Замір throughput (req/s) vs concurrent clients -> CSV + PNG
│   └── run_benchmarks.py              # Оркестратор: збір заліза, тести запитів, генерація RESULTS.md
└── benchmarks/
    ├── indexing_scaling.csv           # Сирі метрики масштабованості індексації
    ├── indexing_scaling.png           # Графік: час побудови індексу та speedup vs потоки
    ├── query_throughput.csv           # Сирі метрики пропускної здатності (REST + WS/Ollama)
    ├── query_throughput.png           # Графік: throughput (req/s) та latency vs клієнти
    └── RESULTS.md                     # Параметри заліза, таблиця запитів, CPU vs GPU, аналіз вузьких місць
```

---

## 2. Обґрунтування вибору C++ бібліотек та дизайну власної потокобезпечної хеш-таблиці

### 2.1. Вибір бібліотек (детермінована збірка в Ubuntu 24.04 та Docker)

Усі сторонні бібліотеки встановлюються безпосередньо з офіційних репозиторіїв Ubuntu 24.04 (`apt-get`) — жодних крихких `git submodule`, ручного збирання сторонніх SDK або нестабільного скачування залежностей під час `cmake`:

| Завдання | Бібліотека | Пакет Ubuntu 24.04 | Обґрунтування |
| :--- | :--- | :--- | :--- |
| **HTTP/1.1 + WebSocket сервер** | **Boost.Beast + Boost.Asio** | `libboost-dev`, `libboost-system-dev` | Header-only (Boost 1.83 у 24.04). Підтримує REST і RFC 6455 WebSocket на одному TCP-порту `:8080` без проблем CORS. Дозволяє приймати сокети в легкому acceptor-циклі та передавати їх у наш **власний `ThreadPool`** (без використання внутрішніх пулів бібліотеки). |
| **JSON парсинг/серіалізація** | **nlohmann/json** | `nlohmann-json3-dev` | Де-факто стандарт для сучасного C++, header-only, строга типізація, просте формування точних JSON-відповідей REST і WS. |
| **HTTP-клієнт (Ollama + CLI)** | **libcurl** | `libcurl4-openssl-dev` | Стабільна системна C-бібліотека з надійними таймаутами (`CURLOPT_TIMEOUT`, `CURLOPT_CONNECTTIMEOUT`), keep-alive і підтримкою потокобезпечного використання (окремий `CURL*` handle на потік / виклик). |
| **Unit-тестування** | **GoogleTest** | `libgtest-dev` | Промисловий стандарт, інтегрується з `CTest` (`find_package(GTest REQUIRED)`), чудово працює під ThreadSanitizer (`-fsanitize=thread`). |
| **Форматування коду** | **clang-format** | `clang-format` (v18) | Єдине автоматичне форматування всіх `.hpp`/`.cpp` за `.clang-format`. |

> **Принцип дотримання вимог:** жодна бібліотека не використовується для пулу потоків (`asio::thread_pool` заборонений — використовуємо власний `core::ThreadPool`), для конкурентного індексу (ніяких TBB/folly — лише власна `index::ConcurrentHashMap`) або для черги до Ollama (лише власна `llm::OllamaQueue`).

### 2.2. Архітектура власної потокобезпечної хеш-таблиці (`ConcurrentHashMap<K, V>`)

Замість одного глобального м'ютекса (який перетворює багатопотокову індексацію на послідовну) та замість обгортки над `std::unordered_map`, ми реалізуємо **власну шардовану хеш-таблицю з відкритим хешуванням (separate chaining) і cache-line ізоляцією**:

1. **Фіксована кількість шардів (Striped Locking):**
   - Таблиця розбита на `NumShards = 64` незалежних шардів (ступінь двійки для швидкої індексації `hash(key) & (NumShards - 1)` без дорогої операції ділення `%`).
   - Кожен шард вирівняний по межі кеш-лінії процесора: `struct alignas(64) Shard`. Це **повністю усуває false sharing** між ядрами CPU, коли сусідні потоки оновлюють м'ютекси різних шардів.
2. **Власна реалізація бакетів та динамічного рехешування всередині кожного шарда:**
   - Кожен шард містить власний динамічний масив бакетів `std::vector<Node*>` (початковий розмір, наприклад, 256 бакетів на шард), лічильник елементів `size_` та власний `mutable std::shared_mutex mutex_`.
   - Колізії вирішуються власним однозв'язним списком `struct Node { K key; V value; size_t hash; Node* next; };`.
   - При перевищенні `load_factor > 0.75` шард виконує локальне подвоєння масиву бакетів (`rehash`) **без блокування інших 63 шардів**.
   - Коректний RAII-деструктор звільняє всі вузли без витоків пам'яті (перевіряється також під ASan/UBSan за потреби).
3. **Забезпечення відсутності Data Races:**
   - **Конкурентне читання (`find`, `read`):** бере `std::shared_lock<std::shared_mutex>` тільки на один цільовий шард. Повертає **копію** значення або виконує переданий read-callback усередині `shared_lock` — зовнішній код ніколи не отримує сирого посилання/вказівника на внутрішні дані вузла, що унеможливлює dangling pointers або гонки під час рехешування.
   - **Конкурентний запис (`upsert`, `update_or_insert`):** бере `std::unique_lock<std::shared_mutex>` тільки на один цільовий шард і виконує модифікацію (наприклад, додавання `Posting` у `std::vector<Posting>` терму) атомарно під ексклюзивним замком шарда.
   - **Перевірка ThreadSanitizer:** спеціальна збірка `cmake -B build-tsan -DENABLE_TSAN=ON` (`-fsanitize=thread -fno-omit-frame-pointer -g`) запускає стрес-тести з одночасними читачами, записувачами та рехешуванням.
4. **Висока масштабованість побудови індексу (1..16 потоків):**
   - **Локальна агрегація на рівні документа (per-document batching):** кожен потік-воркер `ThreadPool` читає один `.txt` файл, токенізує його в локальну структуру `std::vector` / локальну мапу `(term -> {tf, first_offset})` **без жодних блокувань**, після чого одноразово мерджить унікальні терми документа у спільний `ConcurrentHashMap`.
   - Це зменшує кількість захоплень `unique_lock` у 15–40 разів (одне блокування на унікальний терм документа замість кожного входження слова) і при 64 шардах дає мінімальну конкуренцію за замки, що забезпечує виражене прискорення індексації зі зростанням `threads`.
5. **Ранжування результатів пошуку (Okapi BM25 із нормалізацією):**
   - Для кожного терма запиту виконується паралельне/конкурентне читання постинг-списку під `std::shared_lock`.
   - Обчислюється релевантність Okapi BM25 ($k_1 = 1.2$, $b = 0.75$); при WebSocket query expansion оригінальні терми отримують вагу `1.0`, а розширені синоніми — `0.45`, щоб зберегти високу точність (precision) і підвищити повноту (recall).
   - Підсумкові бали нормалізуються до діапазону `(0, 1]` (через `score / (score + k)` або нормування відносно максимального балу), щоб формат відповідав контракту (`"score": 0.95`).

---

## 3. Точна схема Docker Compose (CPU за замовчуванням + окремий NVIDIA GPU override)

### 3.1. Загальна топологія

- **Мережа:** `search-net` (`driver: bridge`) — спільна ізольована мережа для взаємодії сервісів за DNS-іменами (`ollama`, `search-engine`).
- **Volumes:**
  - `ollama_data` (іменований volume) — монтується у `/root/.ollama` контейнера `ollama`, щоб завантажена модель не перекачувалась при кожному перезапуску.
  - `./data:/app/data:ro` (bind mount) — монтує датасет із хоста в режимі читання (за замовчуванням `DATA_DIR=/app/data/sample`; для бенчмарків достатньо передати `DATA_DIR=/app/data/large` без перезбірки образу).
- **Модель за замовчуванням:** `qwen2.5:0.5b` (розмір ~397 МБ, надзвичайно швидка на CPU, миттєва на RTX 3050 4 GiB VRAM, стабільно генерує англійські ключові слова/синоніми). Перевизначається через змінну `OLLAMA_MODEL`.

### 3.2. Базовий файл `docker-compose.yml` (ВИКЛЮЧНО CPU)

Гарантує працездатність команди `docker compose up` зі свіжого клону на будь-якому ПК без NVIDIA GPU та без ручних кроків:

```yaml
services:
  ollama:
    image: ollama/ollama:latest
    container_name: search-ollama
    volumes:
      - ollama_data:/root/.ollama
    networks:
      - search-net
    healthcheck:
      test: ["CMD", "ollama", "list"]
      interval: 5s
      timeout: 5s
      retries: 20
      start_period: 5s
    restart: unless-stopped

  ollama-init:
    image: ollama/ollama:latest
    container_name: search-ollama-init
    depends_on:
      ollama:
        condition: service_healthy
    environment:
      - OLLAMA_HOST=http://ollama:11434
      - OLLAMA_MODEL=${OLLAMA_MODEL:-qwen2.5:0.5b}
    entrypoint: ["/bin/sh", "-c", "ollama pull \"$OLLAMA_MODEL\""]
    networks:
      - search-net
    restart: "no"

  search-engine:
    build:
      context: .
      dockerfile: Dockerfile
    container_name: search-engine
    ports:
      - "${PORT:-8080}:8080"
    environment:
      - PORT=8080
      - DATA_DIR=${DATA_DIR:-/app/data/sample}
      - INDEX_THREADS=${INDEX_THREADS:-4}
      - SERVER_THREADS=${SERVER_THREADS:-16}
      - OLLAMA_URL=http://ollama:11434
      - OLLAMA_MODEL=${OLLAMA_MODEL:-qwen2.5:0.5b}
      - OLLAMA_TIMEOUT_MS=${OLLAMA_TIMEOUT_MS:-15000}
    volumes:
      - ./data:/app/data:ro
    depends_on:
      ollama:
        condition: service_healthy
      ollama-init:
        condition: service_completed_successfully
    networks:
      - search-net
    healthcheck:
      test: ["CMD", "curl", "-fsS", "http://localhost:8080/api/health"]
      interval: 5s
      timeout: 3s
      retries: 15
      start_period: 5s
    restart: unless-stopped

networks:
  search-net:
    driver: bridge

volumes:
  ollama_data:
```

### 3.3. Окремий GPU override-файл `docker-compose.gpu.yml`

**НЕ** називається `docker-compose.override.yml`, щоб не підхоплюватися автоматично на машинах без GPU. Підключається явно: `docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build`.

```yaml
services:
  ollama:
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
```

### 3.4. Послідовність запуску та автоматична готовність
1. Стартує `ollama` → `healthcheck` (`ollama list`) підтверджує готовність API на `:11434`.
2. Стартує одноразовий init-контейнер `ollama-init` → виконує `ollama pull qwen2.5:0.5b` (якщо модель уже є у volume `ollama_data`, перевірка маніфесту завершується за <1 с) і виходить із кодом `0`.
3. Стартує `search-engine` (`condition: service_completed_successfully`) → виконує початкову індексацію `DATA_DIR` на `INDEX_THREADS` потоках → відкриває HTTP/WS `:8080` → `GET /api/health` повертає `{"status":"ok","ollama":true}`.

---

## 4. Поетапний план виконання (Phase 1 .. Phase 9)

> **Правила Git-процесу для кожної фази:**
> 1. Переконатися, що `main` актуальна (`git checkout main && git pull`).
> 2. Створити нову гілку згідно з планом фази.
> 3. Виконати реалізацію серією атомарних комітів у стилі Conventional Commits (`feat:`, `chore:`, `test:`, `docs:`, `fix:`).
> 4. Пройти **усі** критерії приймання фази.
> 5. Запушити гілку, створити PR (`gh pr create`) та змерджити в `main` (`gh pr merge --merge --delete-branch`).

---

### Phase 1: Каркас проєкту, CMake, форматування та тестовий датасет

- [x] **Гілка:** `chore/project-scaffolding`
- [x] **Заголовок PR:** `chore: initialize C++20 CMake build system, formatting, and sample dataset`
- [x] **Файли та завдання:**
  - `.gitignore` — виключити `build/`, `build-tsan/`, `data/large/`, `__pycache__/`, `.venv/`, IDE-файли, артефакти збірки.
  - `.clang-format` — єдині правила форматування C++20 (LLVM-based, 4 пробіли, 100 символів на рядок, сортування `#include`).
  - `CMakeLists.txt` — проєкт C++20 (`CMAKE_CXX_STANDARD 20`, `-Wall -Wextra -Wpedantic`), опція `ENABLE_TSAN` (`-fsanitize=thread -fno-omit-frame-pointer -g`), пошук `Threads`, `Boost`, `nlohmann_json`, `CURL`, `GTest`, таргети `search_core` (статична бібліотека), `search_server`, `search` (CLI) та `ctest`.
  - `include/core/config.hpp`, `src/core/config.cpp` — зчитування конфігурації (`PORT`, `DATA_DIR`, `INDEX_THREADS`, `SERVER_THREADS`, `OLLAMA_URL`, `OLLAMA_MODEL`, `OLLAMA_TIMEOUT_MS`).
  - `src/main.cpp` — мінімальна заглушка запуску (друк конфігурації), щоб каркас компілювався з першої фази.
  - `data/sample/` — 60 змістовних англомовних `.txt` документів (тематика: multithreading, concurrency, distributed systems, databases, machine learning, Linux kernel, networking, compilers; ~150 КБ сумарно).
  - `tests/test_smoke.cpp` — smoke-тест GTest, який перевіряє лінкування `nlohmann/json`, `Boost`, `libcurl` і `Config`.
- [x] **Заплановані атомарні коміти:**
  1. `chore: add .gitignore and .clang-format configuration`
  2. `build: configure CMakeLists.txt for C++20, dependencies, and TSan`
  3. `feat(core): add environment-based server configuration loader`
  4. `chore(data): add English sample text dataset for immediate startup`
  5. `test: add initial GTest smoke test for toolchain verification`
- [x] **Критерії приймання:**
  ```bash
  # Перевірка системних пакетів і збірки Release/Debug + TSan
  cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
  ctest --test-dir build --output-on-failure
  cmake -B build-tsan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DENABLE_TSAN=ON && cmake --build build-tsan -j
  ctest --test-dir build-tsan --output-on-failure
  # Перевірка форматування
  find include src tests -name '*.hpp' -o -name '*.cpp' | xargs clang-format --dry-run --Werror
  # Перевірка наявності sample-датасету
  ls data/sample/*.txt | wc -l  # >= 50
  ```

---

### Phase 2: Власний Thread Pool (`std::thread`, `std::mutex`, `std::condition_variable`)

- [ ] **Гілка:** `feat/thread-pool`
- [ ] **Заголовок PR:** `feat(core): implement custom ThreadPool with futures and TSan tests`
- [ ] **Файли та завдання:**
  - `include/core/thread_pool.hpp`, `src/core/thread_pool.cpp` — власна реалізація `core::ThreadPool`:
    - `std::vector<std::thread> workers_`, `std::queue<std::function<void()>> tasks_`, `std::mutex queue_mutex_`, `std::condition_variable cv_`, `std::condition_variable idle_cv_`.
    - Метод `submit(F&&, Args&&...) -> std::future<std::invoke_result_t<F, Args...>>` із прокиданням винятків через `std::packaged_task`.
    - Метод `wait_all()` для очікування завершення всіх поставлених задач (зручно для батчевої індексації).
    - Метод `thread_count()`, `pending_tasks()`, безпечне завершення в деструкторі (`shutdown()`).
    - Заборона копіювання/переміщення, обробка `num_threads == 0` (кидає `std::invalid_argument` або fallback до 1).
  - `tests/test_thread_pool.cpp` — модульні й стрес-тести:
    - Паралельне виконання 10 000 задач із поверненням результатів через `std::future`.
    - Перевірка прокидання винятків із worker-потоку.
    - Перевірка `wait_all()` та коректного деструктора при непорожній черзі.
    - Перевірка реального паралелізму (`threads=4` виконує 4 задачі паралельно, а не послідовно).
    - Конкурентний `submit()` із кількох потоків одночасно.
- [ ] **Заплановані атомарні коміти:**
  1. `feat(core): implement custom ThreadPool using std::thread and condition_variable`
  2. `test(core): add unit and multithreaded stress tests for ThreadPool`
- [ ] **Критерії приймання:**
  ```bash
  cmake --build build -j && ctest --test-dir build -R ThreadPool --output-on-failure
  cmake --build build-tsan -j && ctest --test-dir build-tsan -R ThreadPool --output-on-failure
  find include src tests -name '*.hpp' -o -name '*.cpp' | xargs clang-format --dry-run --Werror
  ```

---

### Phase 3: Власна потокобезпечна хеш-таблиця та паралельний інвертований індекс

- [ ] **Гілка:** `feat/inverted-index`
- [ ] **Заголовок PR:** `feat(index): implement custom sharded ConcurrentHashMap and parallel InvertedIndex`
- [ ] **Файли та завдання:**
  - `include/index/concurrent_hash_map.hpp` — шаблонна власна хеш-таблиця `index::ConcurrentHashMap<K, V, NumShards = 64>`:
    - Власна структура вузлів `Node` і бакетів `std::vector<Node*>` у кожному `alignas(64) Shard`.
    - Потокобезпечний `std::shared_mutex` на кожен шард.
    - Локальний `rehash` при `load_factor > 0.75`.
    - Потокобезпечні операції: `upsert(key, fn)`, `find_copy(key)`, `read(key, fn)`, `size()`, `clear()`.
  - `include/index/tokenizer.hpp`, `src/index/tokenizer.cpp` — швидкий токенізатор для англійського тексту (lowercase, розбиття за не-ASCII-буквено-цифровими символами, фільтрація базових стоп-слів і занадто коротких токенів, повернення `{token, byte_offset}`).
  - `include/index/document_store.hpp`, `src/index/document_store.cpp` — потокобезпечний реєстр документів (`uint32_t id`, `std::string doc_id`, `std::filesystem::path full_path`, `uint32_t token_count`).
  - `include/index/inverted_index.hpp`, `src/index/inverted_index.cpp` — двигун індексації та пошуку:
    - `build(data_dir, num_threads)` — сканує `.txt` файли, розподіляє їх у власний `ThreadPool(num_threads)`, виконує per-document локальну агрегацію `(term -> {tf, first_offset})` та конкурентне вставлення в `ConcurrentHashMap`.
    - `search(query, limit)` та `search_weighted(weighted_terms, limit)` — Okapi BM25 ранжування з нормалізацією `score` у `(0, 1]`, витяг сніпетів із файлу через `seekg(first_byte_offset)`.
    - Статистика: `document_count()`, `build_time_ms()`, `threads_used()`, `unique_terms()`.
  - `tests/test_concurrent_hash_map.cpp` — unit-тести (insert/update/find/rehash/collisions) + важкий багатопотоковий стрес-тест (8 writer-потоків + 8 reader-потоків одночасно з активним рехешуванням).
  - `tests/test_inverted_index.cpp` — тести токенізатора, ідентичності результатів індексації при `threads=1` і `threads=8`, коректності ранжування BM25, генерації сніпетів, граничних випадків (порожній запит, відсутні слова).
- [ ] **Заплановані атомарні коміти:**
  1. `feat(index): implement custom sharded ConcurrentHashMap with shared_mutex`
  2. `feat(index): add English tokenizer and DocumentStore`
  3. `feat(index): implement parallel InvertedIndex builder and BM25 search with snippets`
  4. `test(index): add unit and TSan concurrency stress tests for hash map and index`
- [ ] **Критерії приймання:**
  ```bash
  cmake --build build -j && ctest --test-dir build --output-on-failure
  # Критична перевірка відсутності data races під ThreadSanitizer
  cmake --build build-tsan -j && ctest --test-dir build-tsan --output-on-failure
  find include src tests -name '*.hpp' -o -name '*.cpp' | xargs clang-format --dry-run --Werror
  ```

---

### Phase 4: Інтеграція з Ollama та синхронізована черга запитів (`OllamaQueue`)

- [ ] **Гілка:** `feat/ollama-queue`
- [ ] **Заголовок PR:** `feat(llm): add OllamaClient and synchronized serial OllamaQueue`
- [ ] **Файли та завдання:**
  - `include/llm/llm_provider.hpp` — абстрактний інтерфейс `ILlmProvider` (`check_health()`, `expand_query(original_query)`), структура `ExpansionResult { std::string original; std::vector<std::string> expanded_terms; bool used_llm; }`.
  - `include/llm/ollama_client.hpp`, `src/llm/ollama_client.cpp` — реалізація через `libcurl`:
    - `check_health()`: `GET <OLLAMA_URL>/api/tags` із коротким таймаутом (1.5 с) → `true | false`.
    - `expand_query(query)`: `POST <OLLAMA_URL>/api/generate` із `model`, `stream: false`, компактним промптом для генерації 4–6 англійських ключових слів/синонімів, стійким парсингом відповіді (JSON-масив або розділений комами список, очищення через `Tokenizer`, дедуплікація) та безпечним fallback на оригінальні токени у разі помилки/таймауту.
  - `include/llm/ollama_queue.hpp`, `src/llm/ollama_queue.cpp` — **власна потокобезпечна черга**:
    - `std::mutex`, `std::condition_variable`, `std::queue<PendingRequest>`, 1 виділений `std::thread worker_`.
    - `enqueue(query)` повертає `std::future<ExpansionResult>` і гарантує, що в `ILlmProvider::expand_query` ніколи не перебуває більше 1 запиту одночасно.
    - Ліміт глибини черги (`max_queue_size`) і безпечне завершення (відхилення невиконаних промісів або завершення при shutdown).
  - `tests/test_ollama_queue.cpp` — unit-тести з `MockLlmProvider`:
    - 32 паралельних клієнтських потоки шлють запити одночасно; `std::atomic<int> in_flight` доводить, що `max_in_flight == 1` протягом усього тесту.
    - Перевірка порядку FIFO, обробки винятків/fallback та коректної зупинки.
- [ ] **Заплановані атомарні коміти:**
  1. `feat(llm): define ILlmProvider interface and implement libcurl OllamaClient`
  2. `feat(llm): implement thread-safe FIFO OllamaQueue with single consumer thread`
  3. `test(llm): add concurrency and serialization tests for OllamaQueue`
- [ ] **Критерії приймання:**
  ```bash
  cmake --build build -j && ctest --test-dir build --output-on-failure
  cmake --build build-tsan -j && ctest --test-dir build-tsan --output-on-failure
  find include src tests -name '*.hpp' -o -name '*.cpp' | xargs clang-format --dry-run --Werror
  ```

---

### Phase 5: HTTP REST API та WebSocket-сервер стрімінгу пайплайну

- [ ] **Гілка:** `feat/http-ws-server`
- [ ] **Заголовок PR:** `feat(server): implement Boost.Beast REST API and WebSocket streaming server`
- [ ] **Файли та завдання:**
  - `include/server/api_handlers.hpp`, `src/server/api_handlers.cpp` — реалізація точного JSON-контракту:
    - `GET /api/health` → HTTP 200 `{ "status": "ok", "ollama": true | false }`
    - `POST /api/index` → запит `{ "threads": 4 }`, валідація (`1..128`), паралельна побудова нового індексу + атомарна підміна snapshot → HTTP 200 `{ "status": "ok", "documents_indexed": ..., "time_ms": ... }`
    - `POST /api/search` → запит `{ "query": "text", "mode": "keyword" }` → HTTP 200 `{ "results": [{"doc_id": "...", "score": 0.95, "snippet": "..."}], "time_ms": ... }`
    - `GET /api/stats` → HTTP 200 `{ "documents": ..., "index_build_time_ms": ..., "threads_used": ... }`
    - Статичні файли Web UI (`GET /`, `/style.css`, `/app.js`) із захистом від path traversal.
  - `include/server/ws_session.hpp`, `src/server/ws_session.cpp` — реалізація `WS /ws/search`:
    - Приймає `{ "query": "search text" }`.
    - Надсилає 3 окремих JSON-фрейми у суворому порядку:
      1. `{ "stage": "query_expansion", "data": { "original": "...", "expanded_terms": [...] } }` (через `OllamaQueue`)
      2. `{ "stage": "keyword_search", "data": { "results": [...], "time_ms": ... } }` (пошук по індексу з оригінальними + розширеними термами)
      3. `{ "stage": "done" }`
  - `include/server/http_server.hpp`, `src/server/http_server.cpp` — TCP-акцептор Boost.Asio/Beast, який передає кожне з'єднання у наш власний `Request ThreadPool` (а WS-апгрейд — у виділений `WS ThreadPool`), коректна обробка `SIGINT`/`SIGTERM`.
  - `src/main.cpp` — повний запуск сервера: ініціалізація `OllamaClient`, `OllamaQueue`, початкова індексація `DATA_DIR`, запуск `HttpServer`.
  - `tests/test_api_integration.py` — інтеграційний скрипт перевірки всіх 4 REST-ендпоінтів, кодів помилок (400/404), точності JSON-схем, порядку 3 етапів `WS /ws/search` та паралельних клієнтських запитів.
- [ ] **Заплановані атомарні коміти:**
  1. `feat(server): implement REST API handlers matching exact JSON contract`
  2. `feat(server): implement WebSocket /ws/search 3-stage streaming session`
  3. `feat(server): implement Boost.Beast HTTP/WS server backed by custom ThreadPool`
  4. `feat(app): wire search_server entrypoint with startup indexing and graceful shutdown`
  5. `test(server): add end-to-end REST and WebSocket integration test suite`
- [ ] **Критерії приймання:**
  ```bash
  cmake --build build -j && ctest --test-dir build --output-on-failure
  cmake --build build-tsan -j && ctest --test-dir build-tsan --output-on-failure
  # Запуск сервера локально та прогін інтеграційних тестів REST + WS
  DATA_DIR=./data/sample PORT=8080 ./build/search_server &
  SERVER_PID=$!
  sleep 2
  curl -sf http://localhost:8080/api/health | jq .
  curl -sf http://localhost:8080/api/stats | jq .
  curl -sf -X POST http://localhost:8080/api/index -H 'Content-Type: application/json' -d '{"threads":4}' | jq .
  curl -sf -X POST http://localhost:8080/api/search -H 'Content-Type: application/json' -d '{"query":"multithreading lock","mode":"keyword"}' | jq .
  python3 tests/test_api_integration.py --url http://localhost:8080
  kill $SERVER_PID && wait $SERVER_PID 2>/dev/null || true
  ```

---

### Phase 6: CLI-клієнт (`./search`) та мінімальний Web UI

- [ ] **Гілка:** `feat/clients-cli-web`
- [ ] **Заголовок PR:** `feat(clients): add C++ CLI client (./search) and live WebSocket Web UI`
- [ ] **Файли та завдання:**
  - `src/cli/main.cpp` — C++ CLI-клієнт (таргет `search`, із опцією встановлення/копіювання в корінь або запуску як `./build/search` та `./search`):
    - Підтримує базовий формат `./search "запит"`.
    - Додаткові прапорці: `--url http://localhost:8080`, `--mode keyword|ws`, `--limit 10`, `--json`, `--help`.
    - Режим `keyword` (за замовчуванням): виконує `POST /api/search` через `libcurl`, виводить читабельну таблицю/список результатів (ранг, `doc_id`, `score`, `snippet`, час виконання).
    - Режим `ws`: підключається до `WS /ws/search` через Boost.Beast WebSocket client і виводить етапи в реальному часі (`[1/3] Query Expansion`, `[2/3] Keyword Search`, `[3/3] Done`).
  - `web/index.html`, `web/style.css`, `web/app.js` — мінімалістичний, але візуально охайний Web UI:
    - Поле пошуку, перемикач режиму (WebSocket + LLM Expansion vs REST Keyword Search).
    - Візуалізація 3 етапів WS-пайплайну в реальному часі (індикатори стану етапів, бейджі `expanded_terms`, час пошуку `time_ms`).
    - Картки результатів (`doc_id`, `score` із прогрес-баром, підсвічений `snippet`).
    - Компактна панель статусу (`GET /api/health` із індикатором Ollama, `GET /api/stats` та форма швидкої переіндексації `POST /api/index` із вибором `threads`).
- [ ] **Заплановані атомарні коміти:**
  1. `feat(cli): implement ./search CLI client with REST and WebSocket streaming modes`
  2. `feat(web): build minimal Web UI with real-time WebSocket pipeline visualization`
- [ ] **Критерії приймання:**
  ```bash
  cmake --build build -j
  # Перевірка CLI у REST та WS режимах проти запущеного сервера
  DATA_DIR=./data/sample PORT=8080 ./build/search_server &
  SERVER_PID=$!
  sleep 2
  ./build/search "thread pool concurrency"
  ./build/search --mode ws "thread pool concurrency"
  # Перевірка роздачі Web UI сервером
  curl -sf http://localhost:8080/ | grep -q "ws/search"
  curl -sf http://localhost:8080/app.js | head -n 5
  kill $SERVER_PID && wait $SERVER_PID 2>/dev/null || true
  find include src tests -name '*.hpp' -o -name '*.cpp' | xargs clang-format --dry-run --Werror
  ```

---

### Phase 7: Контейнеризація Docker Compose (CPU за замовчуванням + NVIDIA GPU override)

- [ ] **Гілка:** `feat/docker-compose-gpu`
- [ ] **Заголовок PR:** `feat(docker): add multi-stage Dockerfile, CPU docker-compose.yml, and NVIDIA GPU override`
- [ ] **Файли та завдання:**
  - `.dockerignore` — ігнорування `build/`, `build-tsan/`, `data/large/`, `.git/`, `benchmarks/*.png`.
  - `Dockerfile` — детермінована multi-stage збірка на `ubuntu:24.04`:
    - `builder`: встановлення `build-essential cmake libboost-dev libboost-system-dev nlohmann-json3-dev libcurl4-openssl-dev`, збірка `search_server` та `search` у `Release`.
    - `runtime`: мінімальний образ `ubuntu:24.04` з `libcurl4t64 ca-certificates curl`, копіюванням бінарників та `web/`.
  - `docker-compose.yml` — **строго CPU-only** конфігурація (сервіси `ollama`, `ollama-init`, `search-engine`, мережа `search-net`, volume `ollama_data`, healthchecks).
  - `docker-compose.gpu.yml` — окремий override (не `docker-compose.override.yml`), який додає NVIDIA GPU виключно до `ollama`.
- [ ] **Заплановані атомарні коміти:**
  1. `build(docker): add multi-stage Dockerfile and .dockerignore`
  2. `feat(docker): add CPU-only docker-compose.yml with Ollama auto-pull init container`
  3. `feat(docker): add separate docker-compose.gpu.yml for NVIDIA GPU passthrough`
- [ ] **Критерії приймання:**
  ```bash
  # 1. Перевірка валідності обох конфігурацій Compose
  docker compose config > /dev/null
  docker compose -f docker-compose.yml -f docker-compose.gpu.yml config > /dev/null
  # Перевірка, що базовий docker-compose.yml НЕ містить жодних GPU/nvidia директив
  ! grep -iE "nvidia|gpu" docker-compose.yml

  # 2. Перевірка базового CPU-запуску (як на будь-якому ПК зі свіжого клону)
  docker compose up -d --build
  # Дочекатися healthy статусу search-engine
  docker compose ps
  curl -sf http://localhost:8080/api/health | jq .  # {"status":"ok","ollama":true}
  python3 tests/test_api_integration.py --url http://localhost:8080 --require-ollama
  docker compose down

  # 3. Перевірка запуску з NVIDIA GPU для Ollama
  docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d
  docker compose ps
  # Перевірка пробросу GPU всередині контейнера ollama
  docker exec search-ollama nvidia-smi
  # Виконання реального WS query expansion і перевірка, що модель завантажена на GPU
  python3 tests/test_api_integration.py --url http://localhost:8080 --require-ollama
  docker exec search-ollama ollama ps  # має показувати GPU offload (напр. 100% GPU)
  docker compose -f docker-compose.yml -f docker-compose.gpu.yml down
  ```

---

### Phase 8: Генератор великого датасету (1–2 ГБ) та бенчмарки масштабованості

- [ ] **Гілка:** `test/scalability-benchmarks`
- [ ] **Заголовок PR:** `test(benchmarks): add 1-2GB dataset generator, scaling benchmarks, plots, and RESULTS.md`
- [ ] **Файли та завдання:**
  - `scripts/requirements.txt` — залежності Python (`matplotlib`, `requests`, `websockets`).
  - `scripts/generate_dataset.py` — швидкий багатопроцесний генератор англомовних `.txt` документів (параметри за замовчуванням: `--docs 10000 --target-gb 1.2 --output data/large --seed 42`):
    - Генерує реалістичні багатотематичні тексти (технології, розподілені системи, алгоритми, бази даних, AI, мережі, безпека, OS) із Zipf-подібним розподілом словника, щоб пошук і ранжування були реалістичними.
    - Детермінований (`--seed 42`), працює за ~10–15 секунд завдяки `multiprocessing`.
  - `scripts/benchmark_indexing.py`:
    - Викликає `POST /api/index` для `threads` ∈ `[1, 2, 4, 8, 12, 16]` на датасеті `data/large` (10 000+ файлів, 1–2 ГБ).
    - Обчислює `time_ms`, `speedup`, `efficiency`, `docs_per_sec`, `mb_per_sec`.
    - Зберігає `benchmarks/indexing_scaling.csv` і будує `benchmarks/indexing_scaling.png` (час побудови vs потоки + графік реального та ідеального лінійного прискорення).
  - `scripts/benchmark_throughput.py`:
    - Заміряє пропускну здатність `POST /api/search` (`req/s`, `p50/p95/p99 latency`) при `1, 2, 4, 8, 16, 32, 64` одночасних клієнтах.
    - Окремо заміряє поведінку `WS /ws/search` під конкурентними клієнтами (`1, 2, 4, 8`) для демонстрації серіалізації в `OllamaQueue`, а також порівнює латентність Ollama у режимах CPU та NVIDIA GPU.
    - Зберігає `benchmarks/query_throughput.csv` і будує `benchmarks/query_throughput.png`.
  - `scripts/run_benchmarks.py` — оркестратор, який фіксує параметри заліза (CPU, ядра/потоки, RAM, GPU, ОС, Docker), запускає таблицю тестових пошукових запитів (keyword vs WS expanded) і генерує/оновлює `benchmarks/RESULTS.md` із сирими таблицями, вбудованими `.png` та інженерним аналізом вузьких місць (Закон Амдала, диск vs CPU, конкуренція за шарди, серійна черга Ollama, GPU vs CPU).
  - Виконання реальних бенчмарків у WSL2 / Docker на 1.2+ ГБ (10 000+ документів) і коміт артефактів `benchmarks/*.csv`, `benchmarks/*.png`, `benchmarks/RESULTS.md` (без самого `data/large/`!).
- [ ] **Заплановані атомарні коміти:**
  1. `feat(scripts): add multiprocessing English 1-2GB dataset generator`
  2. `test(benchmarks): add indexing scaling and query throughput benchmark scripts`
  3. `docs(benchmarks): record 1.2GB scaling results, CSV metrics, PNG plots, and bottleneck analysis`
- [ ] **Критерії приймання:**
  ```bash
  # Генерація датасету 1.2+ ГБ, 10 000+ файлів
  python3 scripts/generate_dataset.py --docs 10000 --target-gb 1.2 --output data/large --seed 42
  du -sh data/large && ls data/large/*.txt | wc -l
  # Перевірка, що data/large ігнорується Git
  git status --short | grep -v "data/large" || true
  # Запуск бенчмарків проти Docker-стеку (GPU і CPU порівняння для Ollama)
  DATA_DIR=/app/data/large docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d
  python3 scripts/run_benchmarks.py --url http://localhost:8080 --dataset-dir data/large
  # Перевірка артефактів і реального прискорення індексації
  ls -lh benchmarks/indexing_scaling.csv benchmarks/indexing_scaling.png benchmarks/query_throughput.csv benchmarks/query_throughput.png benchmarks/RESULTS.md
  cat benchmarks/indexing_scaling.csv  # час для threads=8..16 суттєво менший за threads=1
  docker compose -f docker-compose.yml -f docker-compose.gpu.yml down
  ```

---

### Phase 9: Вичерпна документація (`README.md`) та фінальний аудит

- [ ] **Гілка:** `docs/readme-and-audit`
- [ ] **Заголовок PR:** `docs: write comprehensive README with full API/WS spec and complete final audit`
- [ ] **Файли та завдання:**
  - `README.md` — повна технічна документація репозиторію:
    - Огляд архітектури та власних паралельних компонентів (`ThreadPool`, `ConcurrentHashMap`, `OllamaQueue`).
    - **Повна специфікація REST API та WebSocket** (усі маршрути, методи, заголовки, типи полів запитів/відповідей, приклади `curl` і JSON — 100% синхронізована з кодом).
    - Інструкції запуску:
      - базовий запуск на CPU: `docker compose up --build`;
      - запуск із NVIDIA GPU: `docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build`;
      - локальна збірка через CMake та запуск тестів із ThreadSanitizer.
    - Опис формату й шляху датасету (`data/sample/` vs `scripts/generate_dataset.py` → `data/large/`).
    - Інструкції використання CLI-клієнта (`./search`) та Web UI (`http://localhost:8080`).
    - Інструкції відтворення бенчмарків і зведення результатів із посиланням на `benchmarks/RESULTS.md` та графіки.
  - Оновлення чекбоксів у `PLAN.md` (позначити всі виконані фази).
  - Фінальний аудит: перевірка форматування, усіх тестів (Release + TSan), чистого CPU і GPU запуску Docker, відсутності зайвих/великих файлів у Git.
- [ ] **Заплановані атомарні коміти:**
  1. `docs: add comprehensive README with complete REST/WS API spec and usage guide`
  2. `chore: mark completed phases in PLAN.md after final verification`
- [ ] **Критерії приймання:**
  ```bash
  # 1. Форматування всього C++ коду
  find include src tests -name '*.hpp' -o -name '*.cpp' | xargs clang-format --dry-run --Werror
  # 2. Повний прогін CTest (Release + ThreadSanitizer)
  cmake --build build -j && ctest --test-dir build --output-on-failure
  cmake --build build-tsan -j && ctest --test-dir build-tsan --output-on-failure
  # 3. Перевірка розміру репозиторію (відсутність гігабайтного датасету в Git)
  git ls-files | grep -c "^data/large/" | grep -q "^0$"
  # 4. Фінальний E2E прогін у Docker (CPU за замовчуванням)
  docker compose up -d --build
  python3 tests/test_api_integration.py --url http://localhost:8080 --require-ollama
  docker compose down
  ```
