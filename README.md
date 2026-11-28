# Battlesnake Duels 6.2.0

Змейка ориентирована на **Standard Duels**. На Linux основной поиск выполняет
оригинальный C++17 backend; Python обслуживает HTTP, корневые тактические проверки
и смешанный выбор. Настройки выбранного frozen-кандидата — **80 мс / глубина 10**:
около 65 мс основному поиску и до 15 мс корневому уточнению. Условный горизонт
ограничен `min(12, actual_completed_depth + 4)`; завершение глубины 10 или 12
не гарантируется на каждом запросе.

## Статус проверки

<!-- FINAL_LOCAL_RESULTS_BEGIN -->
**FINAL_LOCAL_RESULTS: PASS.** Все обязательные локальные критерии выполнены.
В новом holdout против прежней v5: **34 победы, 3 поражения, 3 ничьи из 40**
(85% побед в этой выборке). По 20 парам стартов: 17 положительных, 0
отрицательных, 3 равных; односторонний sign-test **p = 0,00000762939453125**.

На четырёх собственных суррогатах кандидат получил **32W/0L/0D**, v5 —
**31W/0L/1D**: против food_race 8 побед вместо 7 побед и 1 ничьей, против
остальных семейств по 8 побед обеих версий. Независимый аудит **104 полных
траекторий пройден**. Сравнивались выбранные рабочие настройки: native 80/10
против Python v5 30/6; результат не изолирует один алгоритмический фактор.

Публикация подготовлена после прохождения критериев. Данный блок не является
подтверждением уже выполненного деплоя. Локальные соперники не являются
учебными эталонами Arena; 85% нельзя переносить на их будущую серию.
<!-- FINAL_LOCAL_RESULTS_END -->

Технические результаты выбранной 6.2.0:

| Проверка | Результат |
|---|---|
| Основной unittest-набор | **156/156**, 14 модулей, 6 файлов фикстур |
| Архивные позиции | 25; регрессий доказанных немедленных побед и новых рисков немедленного поражения нет |
| Живые альтернативы в старых ничьих | Выбраны в 15 из 16 доступных случаев; это не 15 выигранных партий |
| HTTP, последовательно | 80/80; p95 **81,82 мс**, максимум **83,86 мс** |
| HTTP, четыре запроса одновременно | 80/80; p95 **95,92 мс**, максимум **99,46 мс** |
| Все HTTP, включая прогрев | **168/168**, ошибок и ответов ≥500 мс нет |

Отдельные 15 независимых native-тестов — свидетельство проверки при разработке;
они **не входят** в приведённую ниже команду 156 тестов и не заявляются как
дополнительный набор репозиторного CI. HTTP измерен на Linux loopback;
Arena—Render, TLS и холодный запуск проверяются отдельно. Хэши и происхождение
результатов записаны в [MANIFEST.json](MANIFEST.json).

## Какие файлы нужны

Нельзя обновлять только `snake.py`. Проверяемые 13 исходников:

```text
snake.py              duel.py                attacks.py
escape.py             matrix_game.py         opponent_model.py
secondary.py          server.py              gunicorn.conf.py
native_search.py      build_native.py        native_search.cpp
native_search.h
```

Также нужны `requirements.txt`, `.python-version` и `Dockerfile`: вместе это
16 deployment-файлов из MANIFEST. `tests/` содержит основной набор и шесть
фикстур. `_native_search.so` и `native_build.json` создаются при сборке на Linux.

Серверное окружение зафиксировано: **Python 3.12.14**, **Gunicorn 27.0.1**,
один worker `gthread`, четыре потока. Для сборки требуется **GNU g++ с C++17**.
При прямом импорте библиотеки defaults остаются **30 мс / глубина 6**;
HTTP-сервер явно передаёт 80/10. Локальные эксперименты должны передавать
настройки явно.

## Windows 10: тесты и локальный HTTP

Выполняйте команды на машине с файлами проекта. Открытый на другом компьютере
диалог на запуск не влияет. Перейдите в каталог, непосредственно содержащий
`server.py`, и используйте установленный Python 3.12.x:

```powershell
Set-Location "C:\Users\dns\Desktop\LLM2026\battlesnake_duels_v6"
py -3.12 --version
py -3.12 -m unittest discover -s tests -v
py -3.12 -c "import native_search; print(native_search.native_info())"
$env:MOVE_BUDGET_MS = "80"
$env:MAX_DEPTH = "10"
$env:HOST = "127.0.0.1"
$env:PORT = "8000"
py -3.12 server.py
```

Первое окно оставьте открытым. Без совместимой native-библиотеки используется
явный **`python_fallback`**. Linux `.so` не является Windows-сборкой;
одинаковая сила и скорость fallback при том же времени **не обещаются**.
Gunicorn в Windows для этого запуска устанавливать не нужно.

Во втором окне PowerShell, из той же папки:

```powershell
$SnakeUrl = "http://127.0.0.1:8000"
$Health = Invoke-RestMethod -Method Get -Uri "$SnakeUrl/healthz"
$Health | ConvertTo-Json -Depth 8
$Fixture = Get-Content ".\tests\fixtures\v6_actionhero_turn80.json" -Raw | ConvertFrom-Json
$Body = $Fixture.payload | ConvertTo-Json -Depth 30
Invoke-RestMethod -Method Post -Uri "$SnakeUrl/move" -ContentType "application/json" -Body $Body
curl.exe -i "$SnakeUrl/healthz"
```

Ожидается ответ `/move` с `up`, `right`, `down` или `left`. Используйте именно
**`curl.exe`**: `curl` в PowerShell 5.1 может означать `Invoke-WebRequest` с
другим синтаксисом. Адреса вставляйте обычным текстом, без Markdown-скобок.
Остановка локального сервера — `Ctrl+C` в первом окне.

Если уже установлен Docker с Linux containers, native-версию можно собрать
локально. Освободите порт 8000 и выполните:

```powershell
docker build -t battlesnake-native:6.2.0 .
docker run --rm -p 8000:8000 -e MOVE_BUDGET_MS=80 -e MAX_DEPTH=10 battlesnake-native:6.2.0
```

Dockerfile устанавливает g++ в builder-stage и переносит готовую библиотеку
в runtime-образ. Повторите HTTP-проверку: native backend должен быть активен.

## Render: существующий Python Web Service

После прохождения игрового критерия публикуется полный проверенный комплект.
Для существующего сервиса остаются команды:

```text
Build command: pip install -r requirements.txt
Start command: gunicorn --config gunicorn.conf.py server:app
```

Диагностический HTTP endpoint — `/healthz`. У существующего сервиса Render
на момент подготовки релиза настроена TCP-проверка; сокет открывается только
после успешной подготовки native backend. HTTP-проверку `/healthz` также
можно выбрать в настройках сервиса.

В Linux runtime необходим GNU g++. **Менять build command ради C++ не требуется**:
`gunicorn.conf.py` перед началом прослушивания порта проверяет source, header,
builder и binary hashes. Если сборка отсутствует или устарела, запускается
`build_native.py`; при актуальной сборке повторная компиляция пропускается.
Ошибка сборки или неактивный native backend останавливают hosted startup.

Переменные окружения:

| Имя | Значение |
|---|---|
| `MOVE_BUDGET_MS` | `80` |
| `MAX_DEPTH` | `10` |
| `LOG_LEVEL` | `DEBUG` для записи решений проверочной серии |
| `PORT` | Предоставляет хостинг |

Сохранённые переменные Render имеют приоритет над defaults: прежнее
`MAX_DEPTH=2` продолжит ограничивать поиск, пока значение не изменено.
Gunicorn `timeout=30` — таймер процесса в **секундах**, не бюджет хода змейки.
Для Docker-сервиса используйте предоставленный Dockerfile, собирающий C++ заранее.

## Проверка опубликованной версии

Подставьте действительный публичный HTTPS URL в `$SnakeUrl` и повторите запросы.
Для Linux native-сервиса проверьте:

```powershell
$Health = Invoke-RestMethod -Method Get -Uri "$SnakeUrl/healthz"
$Expected = Get-Content ".\MANIFEST.json" -Raw | ConvertFrom-Json
if ($Health.version -ne "6.2.0") { throw "Unexpected version" }
if ($Health.search.move_budget_ms -ne 80 -or $Health.search.max_depth -ne 10) { throw "Unexpected settings" }
if (-not $Health.native.active -or $Health.native.backend -ne "native_cpp") { throw "Native backend is required" }
$Expected.runtime.PSObject.Properties | ForEach-Object {
    $ModuleName = $_.Name
    if ($Health.runtime_manifest.$ModuleName -ne $_.Value) { throw "Source hash mismatch: $ModuleName" }
}
```

Также должны совпадать embedded CPP/header SHA с текущими source/header SHA.
Локальный и Render бинарники могут различаться из-за компилятора/платформы;
фактический deployment binary фиксируется отдельно и сохраняется на всю серию.
Одна строка версии без проверки исходников и backend недостаточна.

На Arena укажите **базовый HTTPS URL**, без `/move`. Адрес `127.0.0.1` доступен
только на локальном ПК. Успешный health подтверждает сервис, но не силу змейки.

## Новая эталонная серия и ограничения

<!-- ARENA_RESULTS_PENDING_BEGIN -->
**ARENA_RESULTS_PENDING: 0/33 новых игр на момент подготовки релиза.** После подтверждённого улучшения и
публикации планируются 11 последовательных раундов Novice → Apprentice →
Journeyman, по 11 игр с каждым. Итоговые W/L/D и новые game IDs будут в отдельном
отчёте. Expert по последнему проверенному доступу Private; проверки четырёх
эталонов ещё нет. Победы при timeout противника будут отмечены отдельно.
<!-- ARENA_RESULTS_PENDING_END -->

Локальная v5 и собственные суррогаты не являются эталонами курса. Оценка
`raw + 100` не является вероятностью победы; будущая случайная еда не
предсказывается, горизонт ограничен, отдельный случайный ход смеси может
проиграть. Некоторые обоснованные ничьи сохраняются. Алгоритм остальных
режимов в `secondary.py` не изменялся.
