"""
Data Science Fundamentals Assessment
Covers: Python basics, statistical foundations, data types, best practices
"""
import statistics as st
import math

# ---------- 1. PYTHON BASICS ----------
def python_basics():
    print("=== 1. PYTHON BASICS ===")
    numbers = [4, 8, 15, 16, 23, 42]
    squares = [n ** 2 for n in numbers]                 # list comprehension
    even_only = [n for n in numbers if n % 2 == 0]       # filtering
    student = {"name": "Aman", "course": "BCA", "marks": [78, 85, 92]}  # dictionary
    unique_marks = set(student["marks"] + [85, 92])      # set removes duplicates
    point = (3, 4)                                       # tuple (immutable)
    print("Squares:", squares)
    print("Even numbers:", even_only)
    print("Average marks:", round(sum(student["marks"]) / len(student["marks"]), 2))
    print("Unique marks:", sorted(unique_marks))
    print("Distance from origin:", math.hypot(*point))

    def factorial(n):
        return 1 if n <= 1 else n * factorial(n - 1)
    print("Factorial of 5:", factorial(5))

    for i in range(1, 4):
        print("Loop iteration", i)

# ---------- 2. STATISTICAL FOUNDATIONS ----------
def statistics_demo():
    print("\n=== 2. STATISTICS ===")
    data = [12, 15, 15, 18, 20, 22, 22, 22, 25, 30]
    mean = st.mean(data)
    median = st.median(data)
    mode = st.mode(data)
    variance = st.pvariance(data)
    std_dev = st.pstdev(data)
    print("Data:", data)
    print("Mean:", mean)
    print("Median:", median)
    print("Mode:", mode)
    print("Variance:", round(variance, 2))
    print("Standard deviation:", round(std_dev, 2))
    print("Range:", max(data) - min(data))
    q = st.quantiles(data, n=4)
    print("Quartiles (Q1, Q2, Q3):", q)

    x = [1, 2, 3, 4, 5]
    y = [2, 4, 5, 4, 5]
    mx, my = st.mean(x), st.mean(y)
    cov = sum((a - mx) * (b - my) for a, b in zip(x, y))
    corr = cov / math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))
    print("Correlation (x, y):", round(corr, 3))

# ---------- 3. DATA TYPES ----------
def data_types_demo():
    print("\n=== 3. DATA TYPES ===")
    samples = [42, 3.14, "Data Science", True, [1, 2], (1, 2), {"a": 1}, {1, 2}, None]
    for s in samples:
        print(f"{str(s):<15} -> {type(s).__name__}")
    print("int('10') + 5 =", int("10") + 5)
    print("float(7) =", float(7))
    print("str(99) + '!' =", str(99) + "!")

    print("\nStatistical data types:")
    types = {
        "Nominal (categorical)": "Gender, City, Blood group",
        "Ordinal (categorical)": "Grades A/B/C, Rating 1-5",
        "Interval (numerical)": "Temperature in Celsius",
        "Ratio (numerical)": "Height, Salary, Age",
    }
    for k, v in types.items():
        print(f"  {k}: {v}")

# ---------- 4. BEST PRACTICES ----------
def clean_data(records):
    """Remove None values and duplicates, then return sorted list."""
    cleaned = [r for r in records if r is not None]
    return sorted(set(cleaned))

def best_practices_demo():
    print("\n=== 4. BEST PRACTICES ===")
    raw = [5, None, 3, 5, 9, None, 3]
    print("Raw data:", raw)
    print("Cleaned data:", clean_data(raw))
    try:
        print(10 / 0)
    except ZeroDivisionError as e:
        print("Handled error:", e)

if __name__ == "__main__":
    python_basics()
    statistics_demo()
    data_types_demo()
    best_practices_demo()
