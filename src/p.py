"""
并行推理脚本 - 支持同时运行多个模型进行推理测试
"""
import os
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import List, Dict, Any
import torch

from anomalib.data import PredictDataset
from anomalib.engine import Engine
from anomalib.models import Patchcore
from src.tools.visualize_heatmap import save_original_and_overlay_with_info
from src.augmentations.augmentation_eval import EvalAugmentation


def single_model_predict(
    ckpt_path: str,
    predict_dir: str,
    output_dir: str,
    threshold: float = 0.36529265046119636,
    use_gpu: bool = True,
    gpu_id: int = 0,
    task_id: int = 0,
) -> Dict[str, Any]:
    """
    单个模型的推理函数（用于多进程调用）
    
    Args:
        ckpt_path: 模型检查点路径
        predict_dir: 待预测图像目录
        output_dir: 结果输出目录
        threshold: 异常检测阈值
        use_gpu: 是否使用GPU
        gpu_id: GPU设备ID（如果使用GPU）
        task_id: 任务ID（用于标识）
    
    Returns:
        包含推理结果的字典
    """
    try:
        start_time = time.time()
        # 获取模型名称（如 model1, model2 等）
        model_name = Path(ckpt_path).stem  # 获取文件名（不含扩展名），如 model1
        
        print(f"[任务 {task_id}] 开始推理模型: {model_name}")
        print(f"[任务 {task_id}] 检查点路径: {ckpt_path}")
        
        # 设置设备
        if use_gpu and torch.cuda.is_available():
            device = f"cuda:{gpu_id % torch.cuda.device_count()}"
            print(f"[任务 {task_id}] 使用设备: {device}")
        else:
            device = "cpu"
            print(f"[任务 {task_id}] 使用设备: CPU")
        
        # 初始化模型和引擎
        model = Patchcore()
        engine = Engine(
            accelerator="gpu" if use_gpu and torch.cuda.is_available() else "cpu",
            devices=1,
        )
        
        # 准备数据集
        dataset = PredictDataset(
            path=predict_dir,
            #transform=EvalAugmentation(),
            image_size=(256, 256),
        )
        
        # 执行推理
        predictions = engine.predict(
            model=model,
            dataset=dataset,
            ckpt_path=ckpt_path,
        )
        
        # 处理结果
        results = {
            "model_name": model_name,
            "ckpt_path": ckpt_path,
            "task_id": task_id,
            "total_images": 0,
            "ng_count": 0,
            "ok_count": 0,
            "scores": [],
            "success": True,
            "error": None,
            "time_cost": 0,
        }
        
        # 创建输出目录 - 每个模型的结果保存在独立的子目录中
        # 例如: results_parallel/model1/, results_parallel/model2/ 等
        model_output_dir = Path(output_dir) / model_name
        model_output_dir.mkdir(parents=True, exist_ok=True)
        print(f"[任务 {task_id}] 结果将保存到: {model_output_dir}")
        
        if predictions is not None:
            for prediction in predictions:
                image_path = prediction.image_path[0]
                anomaly_map = prediction.anomaly_map
                pred_score = prediction.pred_score
                
                score = float(pred_score.max())
                results["scores"].append(score)
                results["total_images"] += 1
                
                if score >= threshold:
                    pred_label = "NG"
                    results["ng_count"] += 1
                else:
                    pred_label = "OK"
                    results["ok_count"] += 1
                
                # 保存可视化结果
                # save_original_and_overlay_with_info(
                #     image_path,
                #     anomaly_map,
                #     pred_label,
                #     pred_score,
                #     save_dir=str(model_output_dir),
                # )
        
        elapsed_time = time.time() - start_time
        results["time_cost"] = elapsed_time
        
        print(f"[任务 {task_id}] 完成! 模型: {model_name}, "
              f"总图像: {results['total_images']}, "
              f"NG: {results['ng_count']}, OK: {results['ok_count']}, "
              f"耗时: {elapsed_time:.2f}秒")
        
        return results
        
    except Exception as e:
        print(f"[任务 {task_id}] 错误: {str(e)}")
        return {
            "model_name": Path(ckpt_path).stem if ckpt_path else "unknown",
            "ckpt_path": ckpt_path,
            "task_id": task_id,
            "success": False,
            "error": str(e),
            "time_cost": 0,
        }


def find_model_checkpoints(model_dir: str, max_models: int = 20) -> List[str]:
    """
    查找所有可用的模型检查点（从 model 目录）
    
    Args:
        model_dir: 模型目录路径
        max_models: 最大模型数量
    
    Returns:
        检查点路径列表（按数字顺序排序）
    """
    model_path = Path(model_dir)
    checkpoints = []
    
    # 查找所有 model*.ckpt 文件
    for ckpt_file in model_path.glob("model*.ckpt"):
        if ckpt_file.exists():
            checkpoints.append(str(ckpt_file))
    
    # 按数字顺序排序（处理 model1, model2, ..., model10, model11 等）
    def extract_number(filename):
        """从文件名中提取数字，用于排序"""
        import re
        match = re.search(r'model(\d+)', Path(filename).stem)
        if match:
            return int(match.group(1))
        return 0
    
    checkpoints.sort(key=extract_number)
    
    return checkpoints[:max_models]


def main():
    """主函数 - 并行推理多个模型"""
    
    # ========== 配置参数 ==========
    # 模型目录（包含 model1.ckpt, model2.ckpt 等）
    MODEL_DIR = "E:/develop/code/anomalib/model"
    
    # 待预测图像目录
    PREDICT_DIR = "E:/develop/code/anomalib/datasets/a_dataset/good"
    
    # 输出目录（每个模型的结果会保存在此目录下的独立子目录中）
    OUTPUT_DIR = "E:/develop/code/anomalib/datasets/a_dataset/results_parallel"
    
    # 异常检测阈值
    THRESHOLD = 0.36529265046119636
    
    # 要使用的模型列表（可以指定使用哪些模型）
    # 例如: ["model1", "model2", "model3"] 表示只使用这3个模型
    # 如果设置为 None，则使用前 MAX_MODELS 个模型
    #SELECTED_MODELS = None  # 或 ["model1", "model2", "model3", "model4", "model5"]
    # 最大模型数量（当 SELECTED_MODELS 为 None 时使用）
    #MAX_MODELS = 20
    
    # 并行任务数量（会自动设置为选中的模型数量）
    # 如果手动设置，会限制并行数量
    #MAX_WORKERS = None  # None 表示使用所有选中的模型并行


    SELECTED_MODELS = [
    "model1", "model2", "model3", "model4", "model5",
    "model6", "model7", "model8", "model9", "model10",
     "model11",
]
    MAX_WORKERS = 11  # 但只同时运行2个（分批处理）
    MAX_MODELS = 11

    
    # 是否使用GPU（如果为False，则使用CPU）
    USE_GPU = True
    
    # GPU分配策略：
    # - "round_robin": 轮询分配GPU（适合多GPU）
    # - "single": 所有任务使用同一个GPU（适合单GPU，但可能显存不足）
    GPU_STRATEGY = "single"  # 或 "single"
    
    # ========== 自动查找模型 ==========
    print("=" * 60)
    print("开始查找模型检查点...")
    all_checkpoints = find_model_checkpoints(MODEL_DIR, max_models=MAX_MODELS)
    
    if not all_checkpoints:
        print(f"错误: 在 {MODEL_DIR} 中未找到模型检查点!")
        return
    
    # 根据 SELECTED_MODELS 筛选要使用的模型
    if SELECTED_MODELS is not None:
        # 用户指定了要使用的模型
        checkpoints = []
        for ckpt_path in all_checkpoints:
            model_name = Path(ckpt_path).stem
            if model_name in SELECTED_MODELS:
                checkpoints.append(ckpt_path)
        
        if not checkpoints:
            print(f"错误: 在选定的模型列表 {SELECTED_MODELS} 中未找到匹配的模型!")
            print(f"可用的模型: {[Path(c).stem for c in all_checkpoints]}")
            return
        
        print(f"用户指定使用 {len(checkpoints)} 个模型:")
    else:
        # 使用所有找到的模型
        checkpoints = all_checkpoints
        print(f"找到 {len(checkpoints)} 个模型（将全部使用）:")
    
    for i, ckpt in enumerate(checkpoints, 1):
        model_name = Path(ckpt).stem
        print(f"  {i}. {model_name}: {ckpt}")
    
    # 设置并行任务数量
    if MAX_WORKERS is None:
        MAX_WORKERS = len(checkpoints)  # 使用所有选中的模型并行
        print(f"\n并行任务数: {MAX_WORKERS} (使用所有选中的模型)")
    else:
        MAX_WORKERS = min(MAX_WORKERS, len(checkpoints))  # 不超过选中的模型数量
        print(f"\n并行任务数: {MAX_WORKERS} (限制为 {MAX_WORKERS} 个)")
    
    # ========== 检查GPU ==========
    if USE_GPU:
        if torch.cuda.is_available():
            num_gpus = torch.cuda.device_count()
            print(f"\n检测到 {num_gpus} 个GPU设备")
            for i in range(num_gpus):
                print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
            
            if GPU_STRATEGY == "single" and num_gpus > 0:
                print(f"\n警告: 所有任务将使用 GPU 0，可能导致显存不足!")
                print("建议: 如果显存不足，请设置 MAX_WORKERS 为较小值（如 2-4）")
        else:
            print("\n警告: 未检测到GPU，将使用CPU进行推理")
            USE_GPU = False
    
    # ========== 创建输出目录 ==========
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    
    # ========== 并行推理 ==========
    print("\n" + "=" * 60)
    print(f"开始并行推理 {len(checkpoints)} 个模型...")
    print(f"并行任务数: {MAX_WORKERS}")
    print(f"使用设备: {'GPU' if USE_GPU else 'CPU'}")
    print("=" * 60)
    
    start_time = time.time()
    all_results = []
    
    # 准备任务参数
    tasks = []
    for idx, ckpt_path in enumerate(checkpoints):
        if GPU_STRATEGY == "round_robin" and USE_GPU and torch.cuda.is_available():
            gpu_id = idx % torch.cuda.device_count()
        else:
            gpu_id = 0
        
        tasks.append({
            "ckpt_path": ckpt_path,
            "predict_dir": PREDICT_DIR,
            "output_dir": OUTPUT_DIR,
            "threshold": THRESHOLD,
            "use_gpu": USE_GPU,
            "gpu_id": gpu_id,
            "task_id": idx,
        })
    
    # 使用进程池并行执行
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # 提交所有任务
        future_to_task = {
            executor.submit(single_model_predict, **task): task
            for task in tasks
        }
        
        # 收集结果
        for future in as_completed(future_to_task):
            task = future_to_task[future]
            try:
                result = future.result()
                all_results.append(result)
            except Exception as e:
                print(f"[任务 {task['task_id']}] 执行失败: {str(e)}")
                all_results.append({
                    "model_name": Path(task['ckpt_path']).stem,
                    "task_id": task['task_id'],
                    "success": False,
                    "error": str(e),
                })
    
    # ========== 汇总结果 ==========
    total_time = time.time() - start_time
    
    print("\n" + "=" * 60)
    print("推理完成! 汇总结果:")
    print("=" * 60)
    
    successful = [r for r in all_results if r.get("success", False)]
    failed = [r for r in all_results if not r.get("success", False)]
    
    print(f"\n成功: {len(successful)}/{len(all_results)}")
    print(f"失败: {len(failed)}/{len(all_results)}")
    print(f"总耗时: {total_time:.2f}秒")
    print(f"平均每个模型: {total_time/len(all_results):.2f}秒")
    
    if successful:
        print("\n成功模型详情:")
        for result in sorted(successful, key=lambda x: x.get("task_id", 0)):
            print(f"  {result['model_name']:10s} | "
                  f"图像: {result.get('total_images', 0):3d} | "
                  f"NG: {result.get('ng_count', 0):3d} | "
                  f"OK: {result.get('ok_count', 0):3d} | "
                  f"耗时: {result.get('time_cost', 0):6.2f}秒")
            if result.get('scores'):
                scores = result['scores']
                print(f"            | 得分范围: {min(scores):.3f} ~ {max(scores):.3f} | "
                      f"平均: {sum(scores)/len(scores):.3f}")
    
    if failed:
        print("\n失败模型:")
        for result in failed:
            print(f"  {result.get('model_name', 'unknown')}: {result.get('error', 'unknown error')}")
    
    print(f"\n所有结果已保存到: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()

