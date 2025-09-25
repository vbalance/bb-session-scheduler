"""
Планировщик рабочих смен
========================

Математическая задача распределения работников по времени:
- X работников (от 2 до 5) должны работать непрерывно 24/7
- Каждый работник работает от min_shift до max_shift минут подряд
- Нагрузка должна быть равномерно распределена между всеми работниками
- Переходы между днями должны исключать повторение одного работника

Пример использования:
    scheduler = WorkScheduler(
        num_workers=3,
        min_shift_duration=5,
        max_shift_duration=30
    )
    schedule = scheduler.generate_schedule(days=2)
    scheduler.visualize_schedule(schedule)
"""

import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta
from typing import List, Dict, Tuple

from collections import defaultdict
from config import MIN_SHIFT_DURATION, MAX_SHIFT_DURATION, NUM_WORKERS

class WorkScheduler:
    """Планировщик рабочих смен с равномерным распределением нагрузки."""

    def __init__(self):
        """
        Инициализация планировщика.
        Все параметры берутся из config.py
        """
        if not 2 <= NUM_WORKERS <= 5:
            raise ValueError("Количество работников должно быть от 2 до 5")
        if MIN_SHIFT_DURATION >= MAX_SHIFT_DURATION:
            raise ValueError("Минимальная продолжительность должна быть меньше максимальной")

        self.num_workers = NUM_WORKERS
        self.min_shift_duration = MIN_SHIFT_DURATION
        self.max_shift_duration = MAX_SHIFT_DURATION
        self.minutes_per_day = 24 * 60  # 1440 минут в сутках

        # Цвета для визуализации каждого работника
        self.worker_colors = plt.cm.Set3(np.linspace(0, 1, self.num_workers))
    
    def _generate_random_shift_duration(self) -> int:
        """Генерирует случайную продолжительность смены."""
        return random.randint(self.min_shift_duration, self.max_shift_duration)
    
    def _calculate_target_minutes_per_worker(self, total_minutes: int) -> int:
        """Вычисляет целевое количество минут работы для каждого работника."""
        return total_minutes // self.num_workers
    
    def _generate_shifts_for_worker(self, target_minutes: int) -> List[int]:
        """
        Генерирует список смен для одного работника.
        
        Args:
            target_minutes: Целевое количество минут для этого работника
        
        Returns:
            Список продолжительностей смен
        """
        shifts = []
        remaining_minutes = target_minutes

        while remaining_minutes > 0:
            min_shift = self.min_shift_duration
            max_shift = min(self.max_shift_duration, remaining_minutes)

            # Если остаток меньше минимума, добавляем его к предыдущей смене
            if remaining_minutes < min_shift:
                if shifts:
                    shifts[-1] += remaining_minutes
                else:
                    shifts.append(remaining_minutes)
                break

            # Корректируем максимум, чтобы остаток после вычитания смены был либо 0, либо >= min_shift_duration
            if remaining_minutes - min_shift < min_shift and remaining_minutes != min_shift:
                shift_duration = remaining_minutes
            else:
                shift_duration = random.randint(min_shift, max_shift)
            shifts.append(shift_duration)
            remaining_minutes -= shift_duration

        # Пост-обработка: рекурсивно объединяем короткие смены и ограничиваем максимум
        while True:
            found_short = False
            i = 0
            while i < len(shifts):
                if shifts[i] < self.min_shift_duration:
                    found_short = True
                    if i > 0:
                        shifts[i-1] += shifts[i]
                        del shifts[i]
                        i -= 1
                    elif len(shifts) > 1:
                        shifts[1] += shifts[0]
                        del shifts[0]
                        i = 0
                    else:
                        shifts[i] = self.min_shift_duration
                else:
                    i += 1
            # Ограничиваем максимальную длину смены после объединения
            for j in range(len(shifts)):
                if shifts[j] > self.max_shift_duration:
                    shifts[j] = self.max_shift_duration
            if not found_short:
                break

        # Финальная корректировка: увеличиваем короткие смены до минимума за счёт уменьшения соседних
        for i in range(len(shifts)):
            if shifts[i] < self.min_shift_duration:
                diff = self.min_shift_duration - shifts[i]
                shifts[i] = self.min_shift_duration
                # Уменьшаем следующую смену, если возможно
                if i + 1 < len(shifts) and shifts[i + 1] - diff >= self.min_shift_duration:
                    shifts[i + 1] -= diff
                # Иначе уменьшаем предыдущую
                elif i > 0 and shifts[i - 1] - diff >= self.min_shift_duration:
                    shifts[i - 1] -= diff
                # Если не удалось, оставляем как есть (редкий случай)

        # Последний проход: объединяем оставшиеся короткие смены
        i = 0
        while i < len(shifts):
            if shifts[i] < self.min_shift_duration:
                if i > 0:
                    shifts[i-1] += shifts[i]
                    del shifts[i]
                    i -= 1
                elif len(shifts) > 1:
                    shifts[1] += shifts[0]
                    del shifts[0]
                    i = 0
                else:
                    shifts[i] = self.min_shift_duration
            else:
                i += 1

        # Ограничиваем максимальную длину смены
        for i in range(len(shifts)):
            if shifts[i] > self.max_shift_duration:
                shifts[i] = self.max_shift_duration

        return shifts
    
    def _distribute_shifts_across_time(self, all_shifts: Dict[int, List[int]], 
                                     total_minutes: int, last_worker: int = None) -> List[int]:
        """
        НОВЫЙ АЛГОРИТМ: Создает смены строго по заданным параметрам.
        
        Args:
            all_shifts: Словарь {worker_id: [shift_durations]} (не используется в новом алгоритме)
            total_minutes: Общее количество минут для планирования
            last_worker: ID последнего работника из предыдущего периода
        
        Returns:
            Список worker_id для каждой минуту
        """
        schedule = []
        minute = 0
        
        # Выбираем первого работника (не должен совпадать с последним)
        available_workers = [w for w in range(self.num_workers) if w != last_worker]
        if not available_workers:
            available_workers = list(range(self.num_workers))
        
        current_worker = random.choice(available_workers)
        
        while minute < total_minutes:
            # Вычисляем, сколько времени осталось
            remaining_time = total_minutes - minute
            
            # Определяем максимально возможную длину смены
            max_possible_shift = min(self.max_shift_duration, remaining_time)
            
            # Если остается мало времени для нормальной смены, 
            # подбираем длину так, чтобы не было коротких остатков
            if remaining_time <= self.max_shift_duration:
                # Проверяем, можем ли мы сделать корректную смену
                if remaining_time >= self.min_shift_duration:
                    shift_length = remaining_time  # Используем все оставшееся время
                else:
                    # Если времени критически мало, продлеваем предыдущую смену
                    # (это не должно происходить при правильном планировании)
                    shift_length = remaining_time
            else:
                # Обычная ситуация - генерируем случайную смену
                # Но проверяем, что после неё не останется слишком мало времени
                min_safe_shift = self.min_shift_duration
                max_safe_shift = max_possible_shift
                
                # Если после максимальной смены останется меньше min_shift,
                # корректируем максимум
                if remaining_time - max_safe_shift < self.min_shift_duration and remaining_time - max_safe_shift > 0:
                    max_safe_shift = remaining_time - self.min_shift_duration
                    max_safe_shift = max(min_safe_shift, max_safe_shift)
                
                shift_length = random.randint(min_safe_shift, max_safe_shift)
            
            # Добавляем смену в расписание
            for _ in range(shift_length):
                if minute < total_minutes:
                    schedule.append(current_worker)
                    minute += 1
            
            # Если время закончилось, выходим
            if minute >= total_minutes:
                break
            
            # Выбираем следующего работника (не должен быть текущим)
            next_candidates = [w for w in range(self.num_workers) if w != current_worker]
            if next_candidates:
                current_worker = random.choice(next_candidates)
            else:
                # На случай одного работника
                current_worker = (current_worker + 1) % self.num_workers
        
        return schedule
    
    def generate_schedule(self, days: int):
        """
        Генерирует расписание работы на указанное количество дней с равномерным распределением.
        
        Args:
            days: Количество дней для планирования
        
        Returns:
            Словарь с расписанием и метаданными
        """
        # Создаем расписание день за днем для лучшего контроля баланса
        full_schedule = []
        last_worker = None
        
        for day in range(days):
            # Генерируем сбалансированное расписание для одного дня
            day_schedule = self._generate_balanced_day_schedule(last_worker)
            full_schedule.extend(day_schedule)
            
            # Запоминаем последнего работника дня для следующего дня
            if day_schedule:
                last_worker = day_schedule[-1]
        
        # Подготавливаем результат
        total_minutes = days * self.minutes_per_day
        result = {
            'schedule': full_schedule,
            'days': days,
            'total_minutes': total_minutes,
            'workers': self.num_workers,
            'shift_range': (self.min_shift_duration, self.max_shift_duration),
            'start_time': datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        }
        
        return result
    
    def _generate_balanced_day_schedule(self, last_worker: int = None) -> List[int]:
        """
        Генерирует сбалансированное расписание для одного дня.
        
        Args:
            last_worker: ID последнего работника из предыдущего дня
        
        Returns:
            Список worker_id для каждой минуты дня
        """
        schedule = []
        minute = 0
        
        # Целевое время для каждого работника в день
        target_minutes_per_worker = self.minutes_per_day // self.num_workers
        remaining_minutes = self.minutes_per_day % self.num_workers
        
        # Создаем цели для каждого работника (с учетом остатка)
        worker_targets = {}
        for worker_id in range(self.num_workers):
            worker_targets[worker_id] = target_minutes_per_worker
            if worker_id < remaining_minutes:
                worker_targets[worker_id] += 1
        
        # Отслеживаем фактически отработанное время
        worker_minutes = {worker_id: 0 for worker_id in range(self.num_workers)}
        
        # Выбираем первого работника (не должен совпадать с последним)
        available_workers = [w for w in range(self.num_workers) if w != last_worker]
        if not available_workers:
            available_workers = list(range(self.num_workers))
        
        current_worker = random.choice(available_workers)
        
        while minute < self.minutes_per_day:
            # Определяем максимальную возможную длину смены
            remaining_time = self.minutes_per_day - minute
            max_possible_shift = min(self.max_shift_duration, remaining_time)
            
            if max_possible_shift < self.min_shift_duration:
                # Если остается мало времени, продлеваем предыдущую смену
                for _ in range(remaining_time):
                    if minute < self.minutes_per_day:
                        schedule.append(current_worker)
                        worker_minutes[current_worker] += 1
                        minute += 1
                break
            
            # Генерируем длину смены с учетом баланса
            min_shift = self.min_shift_duration
            max_shift = max_possible_shift
            
            # Корректируем длину смены, чтобы не превысить цель работника сильно
            worker_remaining = worker_targets[current_worker] - worker_minutes[current_worker]
            if worker_remaining > 0:
                max_shift = min(max_shift, worker_remaining + self.min_shift_duration)
            
            # Убеждаемся, что после смены останется достаточно времени для других или используем все время
            if remaining_time - max_shift > 0 and remaining_time - max_shift < self.min_shift_duration:
                # Используем все оставшееся время
                max_shift = remaining_time
            
            shift_length = random.randint(min_shift, max_shift)
            
            # Добавляем смену в расписание
            for _ in range(shift_length):
                if minute < self.minutes_per_day:
                    schedule.append(current_worker)
                    worker_minutes[current_worker] += 1
                    minute += 1
            
            # Выбираем следующего работника, приоритизируя тех, кто отстает
            if minute < self.minutes_per_day:
                # Находим работников, которые отстают от цели
                lagging_workers = []
                for worker_id in range(self.num_workers):
                    if worker_id != current_worker:
                        deficit = worker_targets[worker_id] - worker_minutes[worker_id]
                        if deficit > 0:
                            lagging_workers.append((worker_id, deficit))
                
                if lagging_workers:
                    # Выбираем работника с наибольшим дефицитом
                    lagging_workers.sort(key=lambda x: x[1], reverse=True)
                    current_worker = lagging_workers[0][0]
                else:
                    # Если все работники на уровне, выбираем случайного (кроме текущего)
                    candidates = [w for w in range(self.num_workers) if w != current_worker]
                    if candidates:
                        current_worker = random.choice(candidates)
                    else:
                        current_worker = (current_worker + 1) % self.num_workers
        
        # Пост-обработка: объединяем короткие последовательности работников
        schedule = self._merge_short_worker_sequences(schedule)
        
        return schedule
    
    def _merge_short_worker_sequences(self, schedule: List[int]) -> List[int]:
        """
        Объединяет короткие последовательности одного работника с соседними.
        
        Args:
            schedule: Список worker_id для каждой минуты
        
        Returns:
            Обновленный список без коротких последовательностей
        """
        if not schedule:
            return schedule
        
        # Найдем все последовательности работников и их длины
        sequences = []
        current_worker = schedule[0]
        start_pos = 0
        
        for i in range(1, len(schedule)):
            if schedule[i] != current_worker:
                sequences.append((current_worker, start_pos, i - start_pos))
                current_worker = schedule[i]
                start_pos = i
        
        # Добавляем последнюю последовательность
        sequences.append((current_worker, start_pos, len(schedule) - start_pos))
        
        # Объединяем короткие последовательности
        i = 0
        while i < len(sequences):
            worker, start, length = sequences[i]
            if length < self.min_shift_duration:
                # Пытаемся объединить с предыдущей последовательностью
                if i > 0:
                    prev_worker, prev_start, prev_length = sequences[i-1]
                    # Обновляем расписание: заменяем короткую последовательность на предыдущего работника
                    for j in range(start, start + length):
                        schedule[j] = prev_worker
                    # Обновляем предыдущую последовательность
                    sequences[i-1] = (prev_worker, prev_start, prev_length + length)
                    # Удаляем текущую последовательность
                    del sequences[i]
                    i -= 1
                # Если предыдущей нет, объединяем со следующей
                elif i < len(sequences) - 1:
                    next_worker, next_start, next_length = sequences[i+1]
                    # Обновляем расписание: заменяем короткую последовательность на следующего работника
                    for j in range(start, start + length):
                        schedule[j] = next_worker
                    # Обновляем следующую последовательность
                    sequences[i+1] = (next_worker, start, length + next_length)
                    # Удаляем текущую последовательность
                    del sequences[i]
                    continue
                else:
                    # Единственная последовательность - оставляем как есть
                    pass
            i += 1
        
        return schedule
    
    def _generate_all_shifts_for_period(self, total_minutes: int) -> Dict[int, List[int]]:
        """
        Генерирует все смены для всего периода планирования.
        
        Args:
            total_minutes: Общее количество минут для планирования
        
        Returns:
            Словарь {worker_id: [shift_durations]}
        """
        target_minutes_per_worker = self._calculate_target_minutes_per_worker(total_minutes)
        all_shifts = {}
        
        for worker_id in range(self.num_workers):
            shifts = self._generate_shifts_for_worker(target_minutes_per_worker)
            all_shifts[worker_id] = shifts
        
        return all_shifts
    
    def _redistribute_shifts_for_days(self, all_shifts: Dict[int, List[int]], 
                                    days: int) -> Dict[int, Dict[int, List[int]]]:
        """
        Перераспределяет смены работников по дням для равномерного баланса.
        
        Args:
            all_shifts: Все смены работников
            days: Количество дней
            
        Returns:
            Словарь {day: {worker_id: [shifts]}}
        """
        if days == 1:
            return {0: all_shifts}
        
        # Целевое время на работника в день
        total_minutes_per_day = self.minutes_per_day
        target_minutes_per_worker_per_day = total_minutes_per_day // self.num_workers
        
        # Создаем структуру для хранения смен по дням
        daily_shifts = {}
        for day in range(days):
            daily_shifts[day] = {worker_id: [] for worker_id in range(self.num_workers)}
        
        # Для каждого работника распределяем смены между днями равномерно
        for worker_id, shifts in all_shifts.items():
            worker_shifts = shifts.copy()
            random.shuffle(worker_shifts)  # Перемешиваем для случайности
            
            # Распределяем смены по дням, стремясь к равномерности
            for day in range(days):
                day_total = 0
                day_shifts = []
                
                # Добираем смены для текущего дня до целевого значения
                while day_total < target_minutes_per_worker_per_day and worker_shifts:
                    shift = worker_shifts.pop(0)
                    
                    if day_total + shift <= target_minutes_per_worker_per_day:
                        # Смена полностью помещается в день
                        day_shifts.append(shift)
                        day_total += shift
                    else:
                        # Смена не помещается, разбиваем её
                        remaining_in_day = target_minutes_per_worker_per_day - day_total
                        
                        if remaining_in_day >= self.min_shift_duration:
                            # Добавляем часть смены в текущий день
                            day_shifts.append(remaining_in_day)
                            day_total += remaining_in_day
                            
                            # Оставшуюся часть возвращаем в пул
                            remaining_shift = shift - remaining_in_day
                            if remaining_shift >= self.min_shift_duration:
                                worker_shifts.insert(0, remaining_shift)
                        else:
                            # Оставляем смену для следующего дня
                            worker_shifts.insert(0, shift)
                        break
                
                daily_shifts[day][worker_id] = day_shifts
            
            # Если остались смены, распределяем их по дням
            day_index = 0
            while worker_shifts:
                shift = worker_shifts.pop(0)
                daily_shifts[day_index][worker_id].append(shift)
                day_index = (day_index + 1) % days
        
        return daily_shifts
    
    def visualize_schedule(self, schedule_data: Dict, figsize: Tuple[int, int] = (15, 10)):
        """
        Создает визуализацию расписания работы.
        
        Args:
            schedule_data: Данные расписания от generate_schedule()
            figsize: Размер фигуры для matplotlib
        """
        schedule = schedule_data['schedule']
        days = schedule_data['days']
        start_time = schedule_data['start_time']
        
        # Создаем фигуру с подграфиками: основной график и распределение по дням
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, height_ratios=[3, 1])
        
        # === ОСНОВНОЙ ГРАФИК ===
        shift_info = self._extract_shift_info(schedule)
        
        # Высота полосы для каждого работника
        worker_heights = {}
        for worker_id in range(self.num_workers):
            worker_heights[worker_id] = worker_id * 0.15  # Разные высоты для работников
        
        # Рисуем временную линию
        for minute, worker_id in enumerate(schedule):
            color = self.worker_colors[worker_id]
            y_pos = worker_heights[worker_id]
            ax1.barh(y_pos, 1, left=minute, height=0.12, color=color, alpha=0.8)
        
        # Добавляем подписи длин смен на разных высотах (чередование для читаемости)
        shift_counters = {worker_id: 0 for worker_id in range(self.num_workers)}
        for shift_start, shift_length, worker_id in shift_info:
            if shift_length >= 5:  # Показываем все смены >= 5 минут
                shift_center = shift_start + shift_length / 2
                base_y = worker_heights[worker_id]
                # Смещение по высоте для каждой смены работника (чередование: вверх/вниз)
                offset = ((shift_counters[worker_id] % 3) - 1) * 0.07  # -0.07, 0, +0.07
                y_pos = base_y + offset
                ax1.text(shift_center, y_pos, str(shift_length), 
                        ha='center', va='center', fontsize=8, fontweight='bold',
                        color='black')
                shift_counters[worker_id] += 1
        
        # Настройка основного графика
        ax1.set_xlim(0, len(schedule))
        ax1.set_ylim(-0.1, (self.num_workers - 1) * 0.15 + 0.15)
        ax1.set_ylabel('Работники')
        ax1.set_title(f'Расписание работы {self.num_workers} работников на {days} дн. (цифры = длины смен в минутах)')
        
        # Настраиваем подписи работников по оси Y
        worker_ticks = [worker_heights[w] for w in range(self.num_workers)]
        ax1.set_yticks(worker_ticks)
        ax1.set_yticklabels([f'Работник {w+1}' for w in range(self.num_workers)])
        
        # Добавляем вертикальные линии для разделения дней
        for day in range(1, days):
            day_start = day * self.minutes_per_day
            ax1.axvline(x=day_start, color='red', linestyle='--', alpha=0.7, linewidth=2)
            ax1.text(day_start, (self.num_workers - 1) * 0.15 + 0.05, f'День {day+1}', 
                    ha='left', va='bottom', fontweight='bold', color='red')
        
        # Настройка временной оси
        hour_ticks = []
        hour_labels = []
        for day in range(days):
            for hour in range(0, 24, 6):  # Каждые 6 часов
                minute_pos = day * self.minutes_per_day + hour * 60
                if minute_pos < len(schedule):
                    hour_ticks.append(minute_pos)
                    hour_labels.append(f'{hour:02d}:00')
        
        ax1.set_xticks(hour_ticks)
        ax1.set_xticklabels(hour_labels, rotation=45, ha='right')
        
        # === ГРАФИК РАСПРЕДЕЛЕНИЯ ПО ДНЯМ ===
        daily_stats = self._calculate_daily_worker_statistics(schedule, days)
        
        # Создаем данные для графика
        x_positions = []
        heights = []
        colors = []
        labels = []
        
        bar_width = 0.8
        spacing = 1.0
        
        for day in range(days):
            day_offset = day * (self.num_workers * spacing + 2)  # Отступ между днями
            
            for worker_id in range(self.num_workers):
                minutes = daily_stats[day][worker_id]
                hours = minutes / 60
                
                x_pos = day_offset + worker_id * spacing
                x_positions.append(x_pos)
                heights.append(hours)
                colors.append(self.worker_colors[worker_id])
                labels.append(f'Д{day+1}Р{worker_id+1}')
        
        bars = ax2.bar(x_positions, heights, width=bar_width, color=colors, alpha=0.8)
        
        # Добавляем значения на столбцы
        for bar, x_pos, hours in zip(bars, x_positions, heights):
            if hours > 0:
                ax2.text(x_pos, hours + max(heights)*0.01, f'{hours:.1f}ч',
                        ha='center', va='bottom', fontsize=8, fontweight='bold')
        
        # Настройка графика распределения
        ax2.set_ylabel('Часы работы')
        ax2.set_title('Распределение часов работы по дням и работникам')
        
        # Настройка оси X
        day_centers = []
        for day in range(days):
            day_offset = day * (self.num_workers * spacing + 2)
            center = day_offset + (self.num_workers - 1) * spacing / 2
            day_centers.append(center)
        
        ax2.set_xticks(day_centers)
        ax2.set_xticklabels([f'День {day+1}' for day in range(days)])
        
        # Добавляем разделители между днями
        for day in range(1, days):
            separator_x = day * (self.num_workers * spacing + 2) - 1
            ax2.axvline(x=separator_x, color='gray', linestyle=':', alpha=0.5)
        
        # Добавляем легенду
        legend_elements = [plt.Rectangle((0,0),1,1, facecolor=self.worker_colors[i], 
                                       label=f'Работник {i+1}') 
                          for i in range(self.num_workers)]
        ax1.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1, 1))
        
        plt.tight_layout()
        plt.show()
        
        # Выводим статистику
        self._print_schedule_statistics(schedule_data)
    
    def _calculate_worker_statistics(self, schedule: List[int]) -> Dict[int, int]:
        """Вычисляет статистику работы для каждого работника."""
        worker_minutes = defaultdict(int)
        for worker_id in schedule:
            worker_minutes[worker_id] += 1
        return dict(worker_minutes)
    
    def _print_schedule_statistics(self, schedule_data: Dict):
        """Выводит подробную статистику расписания."""
        schedule = schedule_data['schedule']
        days = schedule_data['days']
        total_minutes = schedule_data['total_minutes']
        
        print(f"\n{'='*60}")
        print(f"СТАТИСТИКА РАСПИСАНИЯ")
        print(f"{'='*60}")
        print(f"Количество работников: {self.num_workers}")
        print(f"Количество дней: {days}")
        print(f"Общее время: {total_minutes} минут ({total_minutes/60:.1f} часов)")
        print(f"Диапазон смен: {self.min_shift_duration}-{self.max_shift_duration} минут")
        
        # Статистика по работникам
        worker_stats = self._calculate_worker_statistics(schedule)
        target_minutes = total_minutes // self.num_workers
        
        print(f"\nРАСПРЕДЕЛЕНИЕ НАГРУЗКИ:")
        print(f"Целевое время на работника: {target_minutes} минут ({target_minutes/60:.1f} часов)")
        
        for worker_id in range(self.num_workers):
            actual_minutes = worker_stats.get(worker_id, 0)
            deviation = actual_minutes - target_minutes
            deviation_pct = (deviation / target_minutes) * 100 if target_minutes > 0 else 0
            
            print(f"Работник {worker_id+1:2d}: {actual_minutes:4d} минут "
                  f"({actual_minutes/60:5.1f} ч) | "
                  f"Отклонение: {deviation:+4d} мин ({deviation_pct:+5.1f}%)")
        
        # Проверка ротации между днями
        print(f"\nРОТАЦИЯ МЕЖДУ ДНЯМИ:")
        if days > 1:
            for day in range(days - 1):
                end_of_day = (day + 1) * self.minutes_per_day - 1
                start_of_next_day = (day + 1) * self.minutes_per_day
                
                if end_of_day < len(schedule) and start_of_next_day < len(schedule):
                    last_worker = schedule[end_of_day]
                    first_worker = schedule[start_of_next_day]
                    
                    status = "✓ OK" if last_worker != first_worker else "✗ ПОВТОР"
                    print(f"День {day+1} → День {day+2}: "
                          f"Работник {last_worker+1} → Работник {first_worker+1} {status}")
        else:
            print("Только один день - проверка ротации не требуется")
        
        # Анализ длин смен
        self._analyze_shift_lengths(schedule)
        
        print(f"{'='*60}")
    
    def _analyze_shift_lengths(self, schedule: List[int]):
        """Анализирует длины смен в расписании."""
        if not schedule:
            return
        
        shifts = []
        current_worker = schedule[0]
        current_shift_length = 1
        
        for i in range(1, len(schedule)):
            if schedule[i] == current_worker:
                current_shift_length += 1
            else:
                shifts.append((current_worker, current_shift_length))
                current_worker = schedule[i]
                current_shift_length = 1
        
        # Добавляем последнюю смену
        shifts.append((current_worker, current_shift_length))
        
        # Анализируем длины смен
        shift_lengths = [length for _, length in shifts]
        invalid_shifts = [length for length in shift_lengths 
                         if length < self.min_shift_duration or length > self.max_shift_duration]
        
        print(f"\nАНАЛИЗ ДЛИН СМЕН:")
        print(f"Общее количество смен: {len(shifts)}")
        print(f"Диапазон длин смен: {min(shift_lengths)}-{max(shift_lengths)} минут")
        print(f"Средняя длина смены: {sum(shift_lengths)/len(shift_lengths):.1f} минут")
        
        if invalid_shifts:
            print(f"⚠️  НАЙДЕНЫ НЕКОРРЕКТНЫЕ СМЕНЫ: {len(invalid_shifts)} из {len(shifts)}")
            print(f"   Некорректные длины: {sorted(set(invalid_shifts))}")
        else:
            print(f"✅ Все смены в допустимом диапазоне {self.min_shift_duration}-{self.max_shift_duration} минут")
        
        # Показываем несколько примеров смен
        print(f"\nПримеры смен:")
        for i, (worker, length) in enumerate(shifts[:10]):
            status = "✅" if self.min_shift_duration <= length <= self.max_shift_duration else "❌"
            print(f"  Смена {i+1}: Работник {worker+1}, {length} мин {status}")
        
        if len(shifts) > 10:
            print(f"  ... и еще {len(shifts) - 10} смен")
    
    def _extract_shift_info(self, schedule: List[int]) -> List[Tuple[int, int, int]]:
        """
        Извлекает информацию о сменах из расписания.
        
        Returns:
            Список кортежей (start_minute, length, worker_id)
        """
        if not schedule:
            return []
        
        shifts = []
        current_worker = schedule[0]
        shift_start = 0
        shift_length = 1
        
        for minute in range(1, len(schedule)):
            if schedule[minute] == current_worker:
                shift_length += 1
            else:
                shifts.append((shift_start, shift_length, current_worker))
                current_worker = schedule[minute]
                shift_start = minute
                shift_length = 1
        
        # Добавляем последнюю смену
        shifts.append((shift_start, shift_length, current_worker))
        
        return shifts
    
    def _calculate_daily_worker_statistics(self, schedule: List[int], days: int) -> Dict[int, Dict[int, int]]:
        """
        Вычисляет статистику работы каждого работника по дням.
        
        Args:
            schedule: Полное расписание
            days: Количество дней
        
        Returns:
            Словарь {day: {worker_id: minutes}}
        """
        daily_stats = {}
        
        for day in range(days):
            daily_stats[day] = {worker_id: 0 for worker_id in range(self.num_workers)}
            
            # Извлекаем расписание для конкретного дня
            day_start = day * self.minutes_per_day
            day_end = min((day + 1) * self.minutes_per_day, len(schedule))
            day_schedule = schedule[day_start:day_end]
            
            # Подсчитываем минуты для каждого работника
            for worker_id in day_schedule:
                daily_stats[day][worker_id] += 1
        
        return daily_stats