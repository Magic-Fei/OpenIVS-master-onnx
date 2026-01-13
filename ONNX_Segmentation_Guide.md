# ONNX分割推理功能集成

## 🎯 **新增功能**

OpenIVS现在支持ONNX分割模型推理，自动识别并处理两种模型类型：
- **检测模型**: YOLOv8格式 `(1, 84, 8400)` 
- **分割模型**: SegFormer格式 `(1, classes, H, W)`

## 🔧 **自动模型识别**

系统根据输出形状自动识别模型类型：

```csharp
// 判断模型类型
if (outputShape.Length == 4 && outputShape[1] > 4) // [1, num_classes, H, W]
{
    _modelType = "segmentation";
    _numClasses = outputShape[1];
}
else if (outputShape.Length == 3) // YOLO格式
{
    _modelType = "detection"; 
}
```

## 📊 **分割模型处理流程**

### 1. **前处理**
```csharp
// 分割模型使用标准化预处理
if (_modelType == "segmentation")
{
    // 使用SegFormer标准化参数
    data[index++] = (pixel[c] - _mean[c]) / _std[c];
}
else
{
    // 检测模型使用简单归一化
    data[index++] = pixel[c] / 255.0f;
}
```

**标准化参数**:
- Mean: `[123.675, 116.28, 103.53]`
- Std: `[58.395, 57.12, 57.375]`

### 2. **后处理**
```csharp
// 创建分割掩码
var segmentationMask = CreateSegmentationMask(outputData, numClasses, outputWidth, outputHeight, confidenceThreshold);

// 调整到原始图像尺寸
var resizedMask = ResizeMask(segmentationMask, originalWidth, originalHeight, outputWidth, outputHeight);

// 计算统计信息
var stats = CalculateSegmentationStats(resizedMask, originalWidth, originalHeight);
```

### 3. **结果输出**
分割结果转换为统一的检测结果格式：
- **CategoryId**: 分割类别ID
- **CategoryName**: 类别名称（如"target", "background"）
- **Score**: 置信度（基于像素占比计算）
- **Bbox**: 分割区域的边界框
- **Area**: 分割区域的像素数量

## 🎨 **分割掩码处理**

### **掩码创建**
```csharp
// 找到每个像素的最大概率类别
for (int c = 0; c < numClasses; c++)
{
    int index = c * height * width + y * width + x;
    if (output[index] > maxProb)
    {
        maxProb = output[index];
        maxClassIndex = c;
    }
}

// 应用阈值过滤
if (maxProb < threshold)
{
    maxClassIndex = 0; // 设为背景
}
```

### **统计计算**
- 像素计数统计
- 边界框计算
- 置信度评估
- 区域分析

## 📝 **使用示例**

```csharp
// 1. 加载分割模型（自动识别）
var onnxManager = new OnnxInferenceManager(statusCallback);
onnxManager.LoadModel("segmentation_model.onnx");

// 2. 执行推理
var result = onnxManager.PerformInference(inputImage);

// 3. 处理结果
foreach (var item in result.SampleResults[0].Results)
{
    Console.WriteLine($"分割区域: {item.CategoryName}");
    Console.WriteLine($"置信度: {item.Score:F2}");
    Console.WriteLine($"像素数量: {item.Area}");
    Console.WriteLine($"边界框: ({item.Bbox[0]}, {item.Bbox[1]}, {item.Bbox[2]}, {item.Bbox[3]})");
}
```

## 🔄 **兼容性**

- ✅ C# 7.3兼容
- ✅ 自动GPU加速检测
- ✅ 与现有检测模型完全兼容
- ✅ 统一的结果格式输出
- ✅ 支持多种分割模型（SegFormer, DeepLab等）

## 🚀 **支持的模型格式**

| 模型类型 | 输入格式 | 输出格式 | 预处理方式 |
|---------|----------|----------|------------|
| 检测模型 | `(1,3,H,W)` | `(1,84,8400)` | 归一化[0,1] |
| 分割模型 | `(1,3,H,W)` | `(1,classes,H,W)` | 标准化处理 |

现在OpenIVS支持更完整的AI推理生态系统，既能进行目标检测，也能进行像素级的图像分割！🎉