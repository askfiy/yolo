from ultralytics import YOLO


# 训练: https://docs.ultralytics.com/zh/modes/train/#resuming-interrupted-trainings
def start_train():
    model = YOLO("yolo11n.pt")
    print("开始训练模型")

    #
    results = model.train(
        data="./data.yaml",
        # 轮数
        epochs=100,
        imgsz=416,
        # 批量: 自动
        batch=-1,
        # 训练的计算设备
        device="mps",
        # 保存至什么目录
        name="YOLO-v1",
    )

    print(f"训练完成! 模型保存在: {results.save_dir}")


# 预测
def start_predict():
    pass


def main():
    print("Hello from delta-force-yolo!")


if __name__ == "__main__":
    main()
