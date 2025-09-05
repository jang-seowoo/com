import cv2
import numpy as np
import time
from collections import defaultdict

class GraphEquationDetector:
    def __init__(self):
        # HuskyLens 연결 (USB 카메라로 연결)
        self.cap = cv2.VideoCapture(0)  # 0번 카메라 (HuskyLens)
        
        # 색상 범위 정의 (HSV 색공간)
        self.color_ranges = {
            'red': [(0, 50, 50), (10, 255, 255), (170, 50, 50), (180, 255, 255)],  # 빨강 (직선)
            'blue': [(100, 50, 50), (130, 255, 255)],     # 파랑 (x축 점)
            'green': [(40, 50, 50), (80, 255, 255)],      # 초록 (y축 점)
            'yellow': [(20, 50, 50), (30, 255, 255)]      # 노랑 (원점)
        }
        
        # 데이터 저장용
        self.origin = None
        self.blue_points = []
        self.green_points = []
        self.line_points = []
        
        # 화면 설정
        self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
    def detect_color_points(self, frame, color_name):
        """특정 색상의 점들을 검출"""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        points = []
        
        if color_name == 'red':
            # 빨강은 두 범위로 나누어 검출
            mask1 = cv2.inRange(hsv, np.array(self.color_ranges[color_name][0]), 
                               np.array(self.color_ranges[color_name][1]))
            mask2 = cv2.inRange(hsv, np.array(self.color_ranges[color_name][2]), 
                               np.array(self.color_ranges[color_name][3]))
            mask = cv2.bitwise_or(mask1, mask2)
        else:
            mask = cv2.inRange(hsv, np.array(self.color_ranges[color_name][0]), 
                              np.array(self.color_ranges[color_name][1]))
        
        # 노이즈 제거
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        # 윤곽선 검출
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 50:  # 최소 면적 필터링
                M = cv2.moments(contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    points.append((cx, cy))
        
        return points, mask
    
    def find_intercept(self, axis_points, line_points, axis='x'):
        """직선이 축과 만나는 절편 계산"""
        if not axis_points or not line_points or self.origin is None:
            return None
        
        origin_x, origin_y = self.origin
        intercept_count = 0
        intercept_sign = 1
        
        if axis == 'x':
            # x절편의 부호 결정
            if any(lp[0] < origin_x for lp in line_points):
                intercept_sign = -1
            
            # 원점에서 가까운 순서로 정렬
            axis_points_sorted = sorted(axis_points, key=lambda p: abs(p[0] - origin_x))
            
            for i, point in enumerate(axis_points_sorted):
                intercept_count = i + 1
                # 직선점과 축점의 거리 확인
                for line_point in line_points:
                    distance = np.sqrt((point[0] - line_point[0])**2 + (point[1] - line_point[1])**2)
                    if distance < 15:  # 허용 오차
                        return intercept_sign * intercept_count
        
        else:  # y절편
            # y절편의 부호 결정 (화면 좌표계에서 y가 클수록 아래)
            if any(lp[1] > origin_y for lp in line_points):
                intercept_sign = -1
            
            # 원점에서 가까운 순서로 정렬
            axis_points_sorted = sorted(axis_points, key=lambda p: abs(p[1] - origin_y))
            
            for i, point in enumerate(axis_points_sorted):
                intercept_count = i + 1
                # 직선점과 축점의 거리 확인
                for line_point in line_points:
                    distance = np.sqrt((point[0] - line_point[0])**2 + (point[1] - line_point[1])**2)
                    if distance < 15:  # 허용 오차
                        return intercept_sign * intercept_count
        
        return None
    
    def calculate_equation(self, x_intercept, y_intercept):
        """직선의 방정식 계산"""
        if x_intercept is None or y_intercept is None:
            return "절편을 찾을 수 없습니다"
        
        if x_intercept == 0 or y_intercept == 0:
            if x_intercept == 0:
                return "x = 0 (y축)"
            else:
                return "y = 0 (x축)"
        
        # 절편형: x/a + y/b = 1
        intercept_form = f"x/{x_intercept} + y/{y_intercept} = 1"
        
        # 기울기-절편형: y = mx + c
        slope = -float(y_intercept) / float(x_intercept)
        slope_intercept_form = f"y = {slope:.2f}x + {y_intercept}"
        
        return f"{intercept_form}\n{slope_intercept_form}"
    
    def draw_detection_results(self, frame):
        """검출 결과를 화면에 표시"""
        # 원점 표시
        if self.origin:
            cv2.circle(frame, self.origin, 8, (0, 255, 255), -1)
            cv2.putText(frame, "Origin", (self.origin[0] + 10, self.origin[1]), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        # x축 점들 표시
        for i, point in enumerate(self.blue_points):
            cv2.circle(frame, point, 5, (255, 0, 0), -1)
            cv2.putText(frame, f"x{i+1}", (point[0] + 5, point[1] - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
        
        # y축 점들 표시
        for i, point in enumerate(self.green_points):
            cv2.circle(frame, point, 5, (0, 255, 0), -1)
            cv2.putText(frame, f"y{i+1}", (point[0] + 5, point[1] - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        
        # 직선 점들 표시
        for point in self.line_points:
            cv2.circle(frame, point, 3, (0, 0, 255), -1)
        
        return frame
    
    def run(self):
        """메인 실행 루프"""
        print("HuskyLens 그래프 방정식 검출기 시작")
        print("사용법:")
        print("- 노란색: 원점")
        print("- 파란색: x축 위의 점들")
        print("- 초록색: y축 위의 점들") 
        print("- 빨간색: 직선 위의 점들")
        print("- 스페이스바: 방정식 계산")
        print("- 'r': 데이터 리셋")
        print("- 'q': 종료")
        
        last_calculation = 0
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("카메라 연결 오류")
                break
            
            # 색상별 점 검출
            yellow_points, _ = self.detect_color_points(frame, 'yellow')
            blue_points, _ = self.detect_color_points(frame, 'blue')
            green_points, _ = self.detect_color_points(frame, 'green')
            red_points, _ = self.detect_color_points(frame, 'red')
            
            # 데이터 업데이트
            if yellow_points:
                self.origin = yellow_points[0]  # 첫 번째 노란 점을 원점으로
            
            self.blue_points = blue_points
            self.green_points = green_points
            self.line_points = red_points
            
            # 검출 결과 표시
            frame = self.draw_detection_results(frame)
            
            # 자동 계산 (3초마다)
            current_time = time.time()
            if (current_time - last_calculation > 3.0 and 
                self.origin and self.blue_points and self.green_points and self.line_points):
                
                x_intercept = self.find_intercept(self.blue_points, self.line_points, 'x')
                y_intercept = self.find_intercept(self.green_points, self.line_points, 'y')
                
                equation = self.calculate_equation(x_intercept, y_intercept)
                print(f"\n=== 방정식 결과 ===")
                print(f"x절편: {x_intercept}")
                print(f"y절편: {y_intercept}")
                print(f"방정식: {equation}")
                print("=" * 20)
                
                last_calculation = current_time
            
            # 상태 정보 표시
            status_text = []
            if self.origin:
                status_text.append(f"Origin: Found")
            if self.blue_points:
                status_text.append(f"X-points: {len(self.blue_points)}")
            if self.green_points:
                status_text.append(f"Y-points: {len(self.green_points)}")
            if self.line_points:
                status_text.append(f"Line-points: {len(self.line_points)}")
            
            for i, text in enumerate(status_text):
                cv2.putText(frame, text, (10, 30 + i * 20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            cv2.imshow('HuskyLens Graph Detector', frame)
            
            # 키보드 입력 처리
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                # 데이터 리셋
                self.origin = None
                self.blue_points = []
                self.green_points = []
                self.line_points = []
                print("데이터 리셋 완료")
            elif key == ord(' '):
                # 수동 계산
                if (self.origin and self.blue_points and 
                    self.green_points and self.line_points):
                    
                    x_intercept = self.find_intercept(self.blue_points, self.line_points, 'x')
                    y_intercept = self.find_intercept(self.green_points, self.line_points, 'y')
                    
                    equation = self.calculate_equation(x_intercept, y_intercept)
                    print(f"\n=== 수동 계산 결과 ===")
                    print(f"x절편: {x_intercept}")
                    print(f"y절편: {y_intercept}")
                    print(f"방정식: {equation}")
                    print("=" * 25)
        
        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    detector = GraphEquationDetector()
    detector.run()
