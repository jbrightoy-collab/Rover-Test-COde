#include <iostream>
#include <vector>
#include <cmath>
#include <utility>
#include <opencv2/opencv.hpp>
#include <dlib/opencv.h>
#include <dlib/image_processing/frontal_face_detector.h>
#include <dlib/image_processing.h>


//
cmake_minimum_required(VERSION 3.10)
project(GazeTracker)

set(CMAKE_CXX_STANDARD 17)

find_package(OpenCV REQUIRED)
find_package(dlib REQUIRED)

add_executable(gaze_tracker main.cpp)
target_link_libraries(gaze_tracker ${OpenCV_LIBS} dlib::dlib)
//

cv::Point midpoint(const dlib::point& p1, const dlib::point& p2) {
    return cv::Point(static_cast<int>((p1.x() + p2.x()) / 2),
                     static_cast<int>((p1.y() + p2.y()) / 2));
}

double get_gaze_ratio(const std::vector<int>& eye_points,
                      const dlib::full_object_detection& facial_landmarks,
                      const cv::Mat& gray) {
    std::vector<cv::Point> eye_region;
    eye_region.reserve(eye_points.size());
    for (int point : eye_points) {
        eye_region.emplace_back(facial_landmarks.part(point).x(),
                                facial_landmarks.part(point).y());
    }

    cv::Mat mask = cv::Mat::zeros(gray.size(), CV_8UC1);
    std::vector<std::vector<cv::Point>> contours = { eye_region };
    cv::polylines(mask, contours, true, cv::Scalar(255), 2);
    cv::fillPoly(mask, contours, cv::Scalar(255));

    cv::Mat eye;
    cv::bitwise_and(gray, gray, eye, mask);

    // Clamp bounding box to image bounds to prevent out-of-range crashes
    cv::Rect bounding_box = cv::boundingRect(eye_region) & cv::Rect(0, 0, gray.cols, gray.rows);
    if (bounding_box.width <= 1 || bounding_box.height <= 0) {
        return 1.0;
    }

    cv::Mat gray_eye = eye(bounding_box);
    if (gray_eye.empty()) {
        return 1.0;
    }

    cv::Mat threshold_eye;
    cv::threshold(gray_eye, threshold_eye, 70, 255, cv::THRESH_BINARY);

    int height = threshold_eye.rows;
    int width = threshold_eye.cols;
    int mid_x = width / 2;

    cv::Mat left_side = threshold_eye(cv::Rect(0, 0, mid_x, height));
    cv::Mat right_side = threshold_eye(cv::Rect(mid_x, 0, width - mid_x, height));

    int left_side_white = cv::countNonZero(left_side);
    int right_side_white = cv::countNonZero(right_side);

    if (left_side_white == 0) {
        return 1.0;
    } else if (right_side_white == 0) {
        return 5.0;
    }
    return static_cast<double>(left_side_white) / static_cast<double>(right_side_white);
}

std::pair<std::vector<cv::Point>, std::vector<cv::Point>>
eyes_contour_points(const dlib::full_object_detection& facial_landmarks) {
    std::vector<cv::Point> left_eye, right_eye;
    left_eye.reserve(6);
    right_eye.reserve(6);

    for (int n = 36; n < 42; ++n) {
        left_eye.emplace_back(facial_landmarks.part(n).x(), facial_landmarks.part(n).y());
    }
    for (int n = 42; n < 48; ++n) {
        right_eye.emplace_back(facial_landmarks.part(n).x(), facial_landmarks.part(n).y());
    }
    return { left_eye, right_eye };
}

double get_blinking_ratio(const std::vector<int>& eye_points,
                          const dlib::full_object_detection& facial_landmarks) {
    std::vector<cv::Point> eye;
    eye.reserve(eye_points.size());
    for (int n : eye_points) {
        eye.emplace_back(facial_landmarks.part(n).x(), facial_landmarks.part(n).y());
    }

    double A = std::hypot(eye[1].x - eye[5].x, eye[1].y - eye[5].y);
    double B = std::hypot(eye[2].x - eye[4].x, eye[2].y - eye[4].y);
    double C = std::hypot(eye[0].x - eye[3].x, eye[0].y - eye[3].y);

    if (C == 0.0) {
        return 0.0;
    }
    return (A + B) / (2.0 * C);
}

int main() {
    // Initialize variables
    cv::Mat keyboard = cv::Mat::zeros(600, 1000, CV_8UC3);
    cv::namedWindow("live Cam Testing", cv::WINDOW_AUTOSIZE);

    int frames = 0;
    int frames_to_blink = 6;

    // Create VideoCapture object
    cv::VideoCapture cap(1); // Use 0 if 1 does not work
    if (!cap.isOpened()) {
        std::cerr << "Error: Could not open camera." << std::endl;
        return -1;
    }

    // Initialize facial feature detector
    dlib::frontal_face_detector detector = dlib::get_frontal_face_detector();
    dlib::shape_predictor predictor;
    try {
        dlib::deserialize("shape_predictor_68_face_landmarks.dat") >> predictor;
    } catch (const std::exception& e) {
        std::cerr << "Error: Could not load shape predictor. Ensure the file is in the correct directory.\n"
                  << e.what() << std::endl;
        return -1;
    }

    const std::vector<int> left_eye_indices = { 36, 37, 38, 39, 40, 41 };
    const std::vector<int> right_eye_indices = { 42, 43, 44, 45, 46, 47 };

    try {
        cv::Mat frame, gray;
        while (true) {
            if (!cap.read(frame) || frame.empty()) {
                std::cerr << "Error: Failed to capture frame." << std::endl;
                break;
            }

            cv::resize(frame, frame, cv::Size(), 0.3, 0.3);
            keyboard.setTo(cv::Scalar(26, 26, 26));
            frames++;

            cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);

            // Wrap OpenCV Mat for dlib (no copy)
            dlib::cv_image<unsigned char> dlib_gray(gray);
            std::vector<dlib::rectangle> faces = detector(dlib_gray);

            for (const auto& face : faces) {
                dlib::full_object_detection landmarks = predictor(dlib_gray, face);
                auto [left_eye, right_eye] = eyes_contour_points(landmarks);

                double left_eye_ratio = get_blinking_ratio(left_eye_indices, landmarks);
                double right_eye_ratio = get_blinking_ratio(right_eye_indices, landmarks);
                double blinking_ratio = (left_eye_ratio + right_eye_ratio) / 2.0;

                cv::polylines(frame, left_eye, true, cv::Scalar(0, 0, 255), 2);
                cv::polylines(frame, right_eye, true, cv::Scalar(0, 0, 255), 2);

                double gaze_ratio_left_eye = get_gaze_ratio(left_eye_indices, landmarks, gray);
                double gaze_ratio_right_eye = get_gaze_ratio(right_eye_indices, landmarks, gray);
                double gaze_ratio = (gaze_ratio_right_eye + gaze_ratio_left_eye) / 2.0;

                // std::cout << "Gaze ratio: " << gaze_ratio << "\n";
                // std::cout << "Blink ratio: " << blinking_ratio << "\n";

                if (blinking_ratio <= 0.20) {
                    std::cout << "Looking Down" << std::endl;
                } else if (blinking_ratio > 0.25) {
                    std::cout << "Looking Up" << std::endl;
                } else if (gaze_ratio <= 1.3) {
                    std::cout << "Looking right." << std::endl;
                } else {
                    std::cout << "Looking left." << std::endl;
                }
            }

            cv::imshow("live Cam Testing", frame);
            int key = cv::waitKey(5);
            if (key == 'q') {
                break;
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
    }

    cap.release();
    cv::destroyAllWindows();
    return 0;
}
