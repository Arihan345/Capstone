import sys; sys.path.insert(0, ".")
from src import standards as S
def test_rows():
    assert S.GRADIENT["mountainous"] == (5.0, 6.0, 7.0) and S.GRADIENT["steep_below_3000m"] == (6.0, 7.0, 8.0)
def test_classes():
    assert S.terrain_class(5) == "plain" and S.terrain_class(40) == "mountainous" and S.terrain_class(70) == "steep"
    assert S.gradient_class("steep", 3500) == S.GRADIENT["mountainous"]
def test_compensation():
    assert S.effective_grade(6.0, 30) == 4.0 and S.effective_grade(3.0, 20) == 3.0
if __name__ == "__main__": test_rows(); test_classes(); test_compensation(); print("standards tests ok")
