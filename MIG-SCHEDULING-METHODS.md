# Протокол проверки Dynamic MIG

[Статья и результаты](MIG-SCHEDULING.md)

## Стенд

Две ноды с H100 PCIe 80 GB в одном сегменте Selectel `ru-7b`, Kubernetes 1.36.6, NVIDIA 620.70.10, GPU Operator 26.7.3, NVIDIA DRA Driver 0.5.1. KAI зафиксирован на `44d1d0a966465c69b1fd0d24b40b9a1ebb73699e`. Для этого коммита Helm передаёт флаг через `scheduler.args.feature-gates: DRAPartitionableDevices=true`. Последовательность действий на шарде: `allocate, consolidation, reclaim, preempt, stalegangeviction`. У GPU Operator активен toolkit, а штатный NVIDIA Device Plugin на двух тестовых нодах отключён. Обе карты публикуют устройства и общие счётчики через DRA. [Конфигурация](data/mig-scheduling/environment.json) · [Руководство NVIDIA Dynamic MIG](https://github.com/kubernetes-sigs/dra-driver-nvidia-gpu/blob/v0.5.1/site/content/docs/guides/gpu-allocation/mig.md)

Базовая загрузка A — существующая реплика Qwen3-4B-Instruct-2507 на `3g.40gb` в слотах 0–3, виден один активный ResourceClaim. Её можно заменить любой закреплённой CUDA-пробой с тем же профилем и начальным положением. На B изначально нет активных claims. Названия нод в опубликованных данных заменены на A и B.

## Первичное размещение

Проверьте, что namespace `llmass` существует, KAI принимает нагрузку в `default-queue`, а две тестовые ноды публикуют `ResourceSlice` для `gpu.nvidia.com`. Скрипту нужен доступ на чтение к нодам, срезам, claims и событиям. Он создаёт временные pod в `llmass` и временный PriorityClass с `preemptionPolicy: Never`. Сверьте политику вытеснения на своём стенде. Проводите измерение вне других изменений GPU-размещений на этих нодах.

```bash
kubectl apply -f data/mig-scheduling/claim-templates.json
kubectl get resourceslices
kubectl -n llmass get resourceclaims
python3 scripts/run_mig_packing.py --nodes "$MIG_NODE_A" "$MIG_NODE_B" --trials 6 > packing.jsonl
python3 scripts/run_mig_packing.py --nodes "$MIG_NODE_A" "$MIG_NODE_B" --trials 6 --seed-second > packing-seeded.jsonl
```

Контейнер использует Python 3.12 с зафиксированным дайджестом. CUDA доступна через DRA и NVIDIA Container Toolkit. Каждая проба вызывает `cuInit`, проверяет, что видит ровно одно CUDA-устройство, считывает число SM и ждёт удаления. Скрипт проверяет крупные запросы независимо на фиксированной раскладке. Для каждой пробы записываются выбранная нода, устройство из `ResourceClaim.status.allocation` и список занятых слотов из `ResourceSlice`. Состояние `Pending` фиксируется после устойчивого отказа DRA в аллокации. После удаления проб скрипт сверяет, что исходные аллокации вернулись.

## Консолидация при запросе `full`

Используйте те же ноды, оставив исходный `3g.40gb` на A. Сценарий предполагает вытеснение **только тестового Deployment**. Зафиксируйте рабочие нагрузки стенда и их права на вытеснение перед экспериментом.

1. На A временно запустите CUDA-пробу `3g.40gb`, закрепив её node affinity. Она займёт слоты 4–7. Запустите Deployment с одной репликой `1g.10gb` через `kai-scheduler`, с разрешённым размещением на A или B, классом `train`, меткой `kai.scheduler/preemptibility: preemptible` и очередью `default-queue`. Проверьте запуск на B, затем удалите временную пробу A.
2. Создайте pod с `llmass-h100-full`, `default-scheduler` и классом `inference`. Дождитесь сообщения DRA об отказе и удалите ожидающий pod.
3. Создайте аналогичный pod с `kai-scheduler`, классом `train` и меткой `kai.scheduler/preemptibility: preemptible`. Сверьте `Evict` на PodGroup, события назначения и имена pod. Проверьте DRA claim и CUDA в обоих новых pod.
4. Удалите тестовый Deployment и pod с `full`. Проверьте, что исходный claim A сохранился.

```bash
kubectl -n kai-scheduler get cm kai-scheduler-default -o jsonpath='{.data.config\.yaml}'
kubectl -n kai-scheduler logs deploy/kai-scheduler-default --since=5m
kubectl -n llmass get events --sort-by=.lastTimestamp
kubectl -n llmass get pods -o wide
kubectl -n llmass get resourceclaims
```

## Построение графиков

```bash
python3 -m pip install -r requirements-figures.txt
python3 scripts/mig_figures.py
```
