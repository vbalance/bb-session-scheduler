# Главный скрипт запуска

from work_scheduler import WorkScheduler
from config import DAYS

if __name__ == "__main__":
    scheduler = WorkScheduler()
    schedule = scheduler.generate_schedule(days=DAYS)
    scheduler.visualize_schedule(schedule)
