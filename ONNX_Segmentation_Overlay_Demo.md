# ONNX分割掩码叠加显示功能

## 🎨 **新增功能概述**

OpenIVS现在支持将分割掩码叠加到原图上显示，提供更直观的分割结果可视化，不再只是显示边界框！

## ✨ **功能特性**

### 1. **智能掩码叠加**
- 自动检测分割模型并生成像素级掩码
- 支持多类别分割，每个类别使用不同颜色
- 可调节叠加透明度（默认0.6）
- 背景区域保持原图不变

### 2. **丰富的颜色映射**
```csharp
// 预定义的类别颜色
case 1: return Color.FromArgb(255, 0, 0);   // 红色
case 2: return Color.FromArgb(0, 255, 0);   // 绿色  
case 3: return Color.FromArgb(0, 0, 255);   // 蓝色
case 4: return Color.FromArgb(255, 255, 0); // 黄色
case 5: return Color.FromArgb(255, 0, 255); // 紫色
// ... 更多颜色
```

### 3. **自动调用机制**
- 检测到分割模型时自动启用掩码叠加
- 无需额外配置，即插即用
- 与检测模型完全兼容

## 🔧 **技术实现**

### **掩码存储**
```csharp
private int[,] _lastSegmentationMask; // 保存最后一次的分割结果

// 在后处理中保存掩码
_lastSegmentationMask = resizedMask;
```

### **叠加算法**
```csharp
// Alpha混合算法
int r = (int)(originalPixel.R * (1 - alpha) + maskColor.R * alpha);
int g = (int)(originalPixel.G * (1 - alpha) + maskColor.G * alpha);
int b = (int)(originalPixel.B * (1 - alpha) + maskColor.B * alpha);
```

### **颜色生成**
- 前8个类别使用预定义的鲜明颜色
- 其他类别使用基于类别ID的一致性随机颜色
- 确保相同类别ID总是显示相同颜色

## 📊 **使用效果**

### **之前**：只有边界框
```
target: 0.85
边界框: (120, 80, 200, 150)
```

### **现在**：像素级掩码叠加
```
target: 0.85
边界框: (120, 80, 200, 150) 
+ 红色分割掩码叠加在原图上
+ 精确显示分割边界
+ 多个分割区域用不同颜色区分
```

## 🎯 **应用场景**

### 1. **工业缺陷检测**
- 焊接缺陷的精确位置显示
- 划痕、裂纹的像素级定位
- 表面质量问题的可视化

### 2. **医学图像分析**
- 病灶区域的精确标注
- 器官分割的可视化
- 异常区域的高亮显示

### 3. **质量控制**
- 产品表面瑕疵检测
- 零件形状异常识别
- 材料分类可视化

## 🚀 **使用方法**

### **步骤1：加载分割模型**
```csharp
// 系统自动识别分割模型格式
onnxManager.LoadModel("segmentation_model.onnx");
// 输出：检测到分割模型, 类别数: 2
```

### **步骤2：执行推理**
```csharp
// 执行推理，自动生成掩码
var result = onnxManager.PerformInference(inputImage);
// 分割掩码自动保存在内部
```

### **步骤3：显示结果**
```csharp
// 自动创建叠加图像显示
// 原图 + 彩色分割掩码 → 显示在界面上
```

## ⚙️ **自定义选项**

### **调整透明度**
```csharp
// 在ModelManager中修改透明度
var overlayImage = _onnxManager.CreateSegmentationOverlay(image, 0.8f); // 更不透明
```

### **自定义颜色**
```csharp
// 在GetSegmentationColor方法中修改颜色映射
case 1: return Color.FromArgb(255, 128, 0); // 橙色
```

### **类别名称**
```csharp
// 在GetSegmentationClassName方法中修改类别名称
case 1: return "defect";    // 缺陷
case 2: return "normal";    // 正常
```

## 💡 **技术优势**

1. **零配置**：自动检测分割模型并启用掩码叠加
2. **高性能**：掩码叠加在内存中完成，速度快
3. **多类别**：支持任意数量的分割类别
4. **一致性**：颜色映射保持一致，便于识别
5. **兼容性**：与现有检测功能完全兼容

现在OpenIVS不仅能检测目标，还能精确显示分割区域的形状和边界！🎨✨