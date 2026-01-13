# ONNX模型推理集成说明

## 新增功能

OpenIVS项目现已支持ONNX格式的模型推理，实现了跨平台的AI推理能力。

## 支持的模型格式

1. **DVP格式** (.dvp) - 本地AI-server接口  
2. **ONNX格式** (.onnx) - 跨平台推理接口 **[新增]**

## ONNX模型特性

- **跨平台支持**: 基于ONNX Runtime，支持Windows、Linux等多平台
- **GPU加速**: 自动检测并优先使用CUDA GPU加速
- **自动识别**: 根据.onnx文件扩展名自动识别并选择ONNX推理方式
- **标准输出**: 与其他模型格式保持一致的输出格式

## 使用方法

### 1. 模型文件选择
在设置界面中，文件选择对话框现在支持ONNX格式：
```
模型文件 (*.dvp;*.onnx)|*.dvp;*.onnx
```

### 2. 自动格式识别
系统会根据文件扩展名自动识别模型类型：
- `.onnx` 文件 → 自动使用ONNX推理方式
- 界面显示：`ONNX（跨平台推理接口）`

### 3. 推理流程
```csharp
// 1. 自动加载ONNX模型
_onnxManager = new OnnxInferenceManager(_statusCallback);
_onnxManager.LoadModel(settings.ModelPath);

// 2. 执行推理
var result = _onnxManager.PerformInference(image);

// 3. 处理结果（与其他格式一致）
foreach (var item in result.SampleResults[0].Results)
{
    Console.WriteLine($"{item.CategoryName}: {item.Score:F2}");
}
```

## 技术实现

### 依赖项
- **Microsoft.ML.OnnxRuntime**: 基础ONNX Runtime
- **Microsoft.ML.OnnxRuntime.Gpu**: GPU加速支持

### 主要组件
- **OnnxInferenceManager**: ONNX推理管理器
- **ModelManager**: 统一模型管理，支持ONNX格式
- **SettingsWindow**: 支持ONNX文件选择和验证

### 核心功能
1. **图像预处理**: 自动调整图像尺寸并归一化
2. **推理执行**: 使用ONNX Runtime进行推理
3. **结果后处理**: 解析YOLO格式输出，支持NMS非极大值抑制
4. **类别映射**: 内置COCO数据集80类别支持

## 模型要求

### 输入格式
- **维度**: [batch, channels, height, width]
- **数据类型**: float32
- **颜色格式**: RGB
- **归一化**: [0, 1]范围

### 输出格式（YOLO）
- **维度**: [batch, boxes, features]
- **Features**: [x, y, w, h, confidence, class1_prob, class2_prob, ...]
- **坐标格式**: 中心点坐标 + 宽高

## 配置参数

### 可调整参数
```csharp
// 推理参数
float confidenceThreshold = 0.5f;  // 置信度阈值
float iouThreshold = 0.4f;         // NMS IoU阈值
int inputHeight = 640;             // 输入图像高度
int inputWidth = 640;              // 输入图像宽度
```

### GPU配置
系统会自动检测GPU支持：
- 优先使用CUDA GPU加速
- GPU不可用时自动降级到CPU推理

## 兼容性

### 系统要求
- Windows 10/11 (x64)
- .NET Framework 4.7.2+
- 可选：NVIDIA GPU + CUDA 11.x

### 模型兼容性
- 支持ONNX 1.x格式模型
- 推荐使用YOLO系列检测模型
- 支持自定义类别数的模型

## 使用示例

1. 准备ONNX格式的YOLO检测模型（如YOLOv5、YOLOv8等）
2. 在OpenIVS设置界面选择.onnx模型文件
3. 系统自动识别为ONNX格式并加载
4. 正常进行图像检测，结果格式与其他模型保持一致

## 注意事项

1. **首次运行**: 首次使用ONNX推理时，系统会自动下载必要的运行时组件
2. **内存占用**: ONNX模型加载会占用一定内存，建议在高内存环境下使用
3. **模型大小**: 大型ONNX模型可能需要较长的加载时间
4. **错误处理**: 如果模型格式不兼容，系统会显示详细的错误信息

通过以上集成，OpenIVS现在支持更广泛的AI模型生态系统，为用户提供了更多的模型选择和部署灵活性。