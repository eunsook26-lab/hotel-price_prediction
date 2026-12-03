import joblib
import pandas as pd


# 1. 모델 불러오기
MODEL_PATH = "models/hotel_price_model.pkl"

model_data = joblib.load(MODEL_PATH)

model = model_data["model"]
average_price = model_data["reference_average_price"]

# 범주형 입력값 목록
meal_options = ["BB", "FB", "HB", "SC", "Undefined"]

market_options = [
    "Aviation", "Complementary", "Corporate", "Direct",
    "Groups", "Offline TA/TO", "Online TA", "Undefined"
]

channel_options = ["Direct", "Corporate", "TA/TO", "GDS", "Undefined"]

room_options = ["A", "B", "C", "D", "E", "F", "G", "H", "L", "P"]

customer_options = [
    "Contract", "Group", "Transient", "Transient-Party"
]


# 범주형 입력값 검증 함수
def get_valid_category(prompt, options):

    value = input(prompt).strip()

    for option in options:
        if value.casefold() == option.casefold():
            return option

    raise ValueError(
        f"올바른 값을 입력하세요. 가능한 값: {', '.join(options)}"
    )


# 2. 숙박 조건 입력
def get_hotel_info():

    print("\n[숙박 조건 입력]")

    hotel = input("호텔 유형 (City Hotel / Resort Hotel): ").strip().title()
    month = input("숙박 월 (예: July): ").strip().title()

    if hotel.strip() not in ["City Hotel", "Resort Hotel"]:
        print("입력 오류: 호텔 유형을 확인하세요.")
        return None

    valid_months = [
        "January", "February", "March", "April",
        "May", "June", "July", "August",
        "September", "October", "November", "December"
    ]

    if month.strip() not in valid_months:
        print("입력 오류: 올바른 월을 입력하세요.")
        return None

    try:
        weekend = int(input("주말 숙박 일수: "))
        weekday = int(input("평일 숙박 일수: "))
        adults = int(input("성인 인원: "))
        children = int(input("아동 인원: "))
        lead_time = int(input("예약 후 숙박까지 남은 일수: "))

        
        meal = get_valid_category(
            "식사 유형 (BB / FB / HB / SC / Undefined): ",
            meal_options
        )

        market_segment = get_valid_category(
            "고객 시장 유형 (예: Online TA / Direct / Corporate): ",
            market_options
        )

        distribution_channel = get_valid_category(
            "예약 경로 (예: TA/TO / Direct / Corporate): ",
            channel_options
        )

        reserved_room_type = get_valid_category(
            "예약 객실 유형 (예: A / B / C): ",
            room_options
        )

        customer_type = get_valid_category(
            "고객 유형 (예: Transient / Contract / Group): ",
            customer_options
        )

        is_repeated_guest = int(input("재방문 고객 여부 (0: 아니오 / 1: 예): "))

        if weekend < 0 or weekday < 0:
            raise ValueError("숙박 일수는 0 이상이어야 합니다.")

        if weekend + weekday <= 0:
            raise ValueError("최소 1박 이상 입력하세요.")

        if adults < 1 or children < 0:
            raise ValueError("인원 입력값을 확인하세요.")

        if lead_time < 0:
            raise ValueError("예약까지 남은 일수는 0 이상이어야 합니다.")

        if is_repeated_guest not in [0, 1]:
            raise ValueError("재방문 여부는 0 또는 1로 입력하세요.")

    except ValueError as e:
        print("입력 오류:", e)
        return None

    return pd.DataFrame([{
        "hotel": hotel.strip(),
        "arrival_date_month": month.strip(),
        "stays_in_weekend_nights": weekend,
        "stays_in_week_nights": weekday,
        "adults": adults,
        "children": children,
        "lead_time": lead_time,
        "meal": meal.strip(),
        "market_segment": market_segment.strip(),
        "distribution_channel": distribution_channel.strip(),
        "reserved_room_type": reserved_room_type.strip(),
        "customer_type": customer_type.strip(),
        "is_repeated_guest": is_repeated_guest
    }]), weekend + weekday


# 3. 기능 1: 숙박 가격 예측
def predict_price():

    print("\n[호텔 숙박 가격 예측]")

    result = get_hotel_info()

    if result is None:
        return

    info, nights = result

    price = round(max(0, model.predict(info)[0]), 2)

    print(f"\n예상 1박 가격: €{price:,.2f}")


# 4. 기능 2: 총비용 계산
def calculate_cost():

    print("\n[숙박 총비용 계산]")

    result = get_hotel_info()

    if result is None:
        return

    info, nights = result

    price = round(max(0, model.predict(info)[0]), 2)
    total = round(price * nights, 2)

    print(f"\n예상 1박 가격: €{price:,.2f}")
    print(f"숙박 일수: {nights}박")
    print(f"예상 총 숙박비: €{total:,.2f}")
    print("※ 세금 및 추가 요금 제외")


# 5. 기능 3: 가격 수준 분석
def analyze_price():

    print("\n[숙박 가격 수준 분석]")

    result = get_hotel_info()

    if result is None:
        return

    info, nights = result

    price = round(max(0, model.predict(info)[0]), 2)

    difference = (price - average_price) / average_price * 100

    print(f"\n예상 가격: €{price:,.2f}")
    print(f"전체 평균 가격: €{average_price:,.2f}")

    if difference > 10:
        print("가격 수준: 평균보다 높은 편")
    elif difference < -10:
        print("가격 수준: 평균보다 낮은 편")
    else:
        print("가격 수준: 평균과 비슷한 편")


# 6. 메인 메뉴
def main():

    while True:

        print("\n================================")
        print("   호텔 숙박 가격 예측 시스템")
        print("================================")
        print("1. 호텔 숙박 가격 예측")
        print("2. 숙박 총비용 계산")
        print("3. 숙박 가격 수준 분석")
        print("0. 프로그램 종료")

        choice = input("\n메뉴 선택: ")

        if choice == "1":
            predict_price()

        elif choice == "2":
            calculate_cost()

        elif choice == "3":
            analyze_price()

        elif choice == "0":
            print("프로그램을 종료합니다.")
            break

        else:
            print("잘못된 선택입니다.")


if __name__ == "__main__":
    main()