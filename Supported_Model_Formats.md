# OpenIVS 支持的模型格式

## 🎯 **概述**

OpenIVS 工业视觉系统目前支持以下AI模型格式，提供灵活的推理方案以满足不同场景需求。

## 📊 **支持的模型格式**

### 1. **DVP格式** (.dvp)
- **描述**: 本地AI-server接口
- **特点**: 通过HTTP API进行推理，支持远程部署
- **适用场景**: 分布式推理、服务器集中推理
- **技术架构**: HTTP客户端 + AI推理服务器

### 2. **ONNX格式** (.onnx) 
- **描述**: 跨平台推理接口
- **特点**: 基于ONNX Runtime，支持GPU加速
- **适用场景**: 跨平台部署、边缘计算、本地推理
- **技术架构**: ONNX Runtime + 本地推理

## 🚀 **推理能力对比**

| 格式 | 部署方式 | GPU支持 | 延迟 | 适用场景 |
|------|----------|---------|------|----------|
| DVP | 服务器部署 | ✅ | 中等 | 集中式推理、多客户端 |
| ONNX | 本地部署 | ✅ | 低 | 边缘计算、实时推理 |

## 🔧 **使用方法**

### DVP模型使用
```csharp
// 自动识别.dvp文件并使用HTTP API推理
var modelManager = new ModelManager();
modelManager.InitializeModel(settings); // 自动检测DVP格式
var result = modelManager.PerformInference(image);
```

### ONNX模型使用
```csharp
// 自动识别.onnx文件并使用ONNX Runtime推理
var modelManager = new ModelManager();
modelManager.InitializeModel(settings); // 自动检测ONNX格式
var result = modelManager.PerformInference(image);
```

## 📝 **模型类型支持**

### 目标检测模型
- **YOLO系列**: YOLOv5, YOLOv8等
- **输出格式**: 边界框 + 类别 + 置信度
- **支持格式**: DVP, ONNX

### 分割模型  
- **SegFormer**: 语义分割模型
- **输出格式**: 像素级分割掩码
- **可视化**: 支持掩码叠加显示
- **支持格式**: ONNX

## 🎨 **可视化功能**

### 检测结果显示
- 边界框绘制
- 类别标签显示
- 置信度数值显示

### 分割结果显示
- 像素级掩码叠加
- 多类别颜色区分
- 可调节透明度混合

## ⚙️ **系统要求**

### DVP格式
- Windows 10/11
- AI推理服务器运行
- 网络连接

### ONNX格式
- Windows 10/11
- .NET Framework 4.7.2+
- 可选: NVIDIA GPU + CUDA 11.x

## 🔄 **迁移指南**

从其他格式迁移到当前支持的格式：

1. **模型转换**: 将现有模型转换为DVP或ONNX格式
2. **配置更新**: 修改模型路径指向新格式文件
3. **自动识别**: 系统会自动检测文件扩展名并选择对应推理方式

## 📞 **技术支持**

如需模型格式转换或技术支持，请参考：
- ONNX模型转换工具
- DVP服务器部署文档
- 性能优化指南

---

**注意**: OpenIVS致力于提供高效、灵活的AI推理解决方案。当前支持的格式能够满足大多数工业视觉应用需求。