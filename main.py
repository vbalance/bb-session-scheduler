# Главный скрипт запуска


from work_scheduler import WorkScheduler
from config import DAYS, SHOW_SCHEDULE_PLOT

if __name__ == "__main__":
    scheduler = WorkScheduler()
    schedule_data = scheduler.generate_schedule(days=DAYS)
    # Всегда выводим статистику и анализ длин смен
    scheduler._print_schedule_statistics(schedule_data)
    # График только если разрешено
    if SHOW_SCHEDULE_PLOT:
        scheduler.visualize_schedule(schedule_data)
