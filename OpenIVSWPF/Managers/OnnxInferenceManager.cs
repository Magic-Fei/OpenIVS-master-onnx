using System;
using System.Collections.Generic;
using System.Drawing;
using System.Linq;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;
using OpenCvSharp.Extensions;
using dlcv_infer_csharp;
using System.Text;

namespace OpenIVSWPF.Managers
{
    /// <summary>
    /// ONNX模型推理管理类
    /// </summary>
    public class OnnxInferenceManager : IDisposable
    {
        private InferenceSession _session;
        private string _modelPath;
        private bool _disposed = false;
        private Action<string> _statusCallback;

        // 模型输入输出信息
        private string _inputName;
        private string _outputName;
        private int[] _inputShape;
        private int _inputHeight = 1024;
        private int _inputWidth = 1024;
        private string _modelType = "segmentation"; // "detection" 或 "segmentation"
        private int _numClasses = 2; // 分割模型的类别数量
        private int[,] _lastSegmentationMask; // 保存最后一次的分割结果
        
        // 分割模型的标准化参数
        private readonly float[] _mean = { 123.675f, 116.28f, 103.53f };
        private readonly float[] _std = { 58.395f, 57.12f, 57.375f };

        public bool IsLoaded => _session != null;
        public string ModelPath => _modelPath;
        public string ModelType => _modelType;
        public bool HasSegmentationMask => _lastSegmentationMask != null;

        public OnnxInferenceManager(Action<string> statusCallback)
        {
            _statusCallback = statusCallback;
        }

        /// <summary>
        /// 加载ONNX模型
        /// </summary>
        /// <param name="modelPath">模型文件路径</param>
        public void LoadModel(string modelPath)
        {
            try
            {
                _statusCallback?.Invoke("正在加载ONNX模型...");

                // 释放之前的会话
                _session?.Dispose();

                // 创建会话选项，优先使用GPU
                var sessionOptions = new SessionOptions();
                try
                {
                    // 尝试使用CUDA提供者
                    sessionOptions.AppendExecutionProvider_CUDA(0);
                    _statusCallback?.Invoke("ONNX推理将使用GPU加速");
                }
                catch
                {
                    // 如果CUDA不可用，使用CPU
                    _statusCallback?.Invoke("ONNX推理将使用CPU");
                }

                // 创建推理会话
                _session = new InferenceSession(modelPath, sessionOptions);
                _modelPath = modelPath;

                // 获取模型输入输出信息
                GetModelInfo();

                _statusCallback?.Invoke($"ONNX模型加载成功: {System.IO.Path.GetFileName(modelPath)}");
            }
            catch (Exception ex)
            {
                _statusCallback?.Invoke($"ONNX模型加载失败: {ex.Message}");
                throw;
            }
        }

        /// <summary>
        /// 获取模型输入输出信息
        /// </summary>
        private void GetModelInfo()
        {
            if (_session == null) return;

            // 获取输入信息
            var inputMetadata = _session.InputMetadata;
            if (inputMetadata.Count > 0)
            {
                // 获取第一个输入
                var firstInputKey = "";
                NodeMetadata firstInputValue = null;
                foreach (var kvp in inputMetadata)
                {
                    firstInputKey = kvp.Key;
                    firstInputValue = kvp.Value;
                    break;
                }
                
                _inputName = firstInputKey;
                _inputShape = firstInputValue.Dimensions;

                // 通常输入格式为 [batch, channels, height, width]
                if (_inputShape.Length >= 4)
                {
                    _inputHeight = _inputShape[2] > 0 ? _inputShape[2] : 1024;
                    _inputWidth = _inputShape[3] > 0 ? _inputShape[3] : 1024;
                }

                _statusCallback?.Invoke($"模型输入: {_inputName}, 形状: [{string.Join(",", _inputShape)}]");
            }

            // 获取输出信息
            var outputMetadata = _session.OutputMetadata;
            if (outputMetadata.Count > 0)
            {
                // 获取第一个输出
                foreach (var kvp in outputMetadata)
                {
                    _outputName = kvp.Key;
                    var outputShape = kvp.Value.Dimensions;
                    
                    // 判断模型类型
                    if (outputShape.Length == 4 && outputShape[1] > 4) // [1, num_classes, H, W]
                    {
                        _modelType = "segmentation";
                        _numClasses = outputShape[1];
                        _statusCallback?.Invoke($"检测到分割模型, 类别数: {_numClasses}");
                    }
                    else if (outputShape.Length == 3) // YOLO格式
                    {
                        _modelType = "detection";
                        _statusCallback?.Invoke("检测到目标检测模型");
                    }
                    
                    break;
                }
                _statusCallback?.Invoke($"模型输出: {_outputName}, 类型: {_modelType}");
            }
        }

        /// <summary>
        /// 执行ONNX模型推理
        /// </summary>
        /// <param name="image">输入图像</param>
        /// <returns>推理结果</returns>
        public Utils.CSharpResult PerformInference(Bitmap image)
        {
            if (_session == null)
                throw new InvalidOperationException("模型未加载");

            IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results = null;
            
            try
            {
                // 预处理图像
                var preprocessedImage = PreprocessImage(image);

                // 创建输入张量
                var inputTensor = new DenseTensor<float>(preprocessedImage, new[] { 1, 3, _inputHeight, _inputWidth });

                // 创建输入
                var inputs = new List<NamedOnnxValue>
                {
                    NamedOnnxValue.CreateFromTensor(_inputName, inputTensor)
                };

                // 执行推理
                results = _session.Run(inputs);
                
                // 根据模型类型选择后处理方式
                if (_modelType == "segmentation")
                {
                    return PostprocessSegmentationResults(results, image.Width, image.Height);
                }
                else
                {
                    return PostprocessResults(results, image.Width, image.Height);
                }
            }
            catch (Exception ex)
            {
                _statusCallback?.Invoke($"ONNX推理失败: {ex.Message}");
                throw;
            }
            finally
            {
                // 手动释放资源
                results?.Dispose();
            }
        }

        /// <summary>
        /// 图像预处理
        /// </summary>
        /// <param name="image">输入图像</param>
        /// <returns>预处理后的张量数据</returns>
        private float[] PreprocessImage(Bitmap image)
        {
            Mat mat = null;
            Mat resized = null;
            Mat rgb = null;
            
            try
            {
                mat = BitmapConverter.ToMat(image);
                resized = new Mat();
                
                // 调整图像大小
                Cv2.Resize(mat, resized, new OpenCvSharp.Size(_inputWidth, _inputHeight));

                // 转换为RGB格式
                rgb = new Mat();
                Cv2.CvtColor(resized, rgb, ColorConversionCodes.BGR2RGB);

                // 归一化到[0,1]范围或使用分割模型的标准化
                var data = new float[3 * _inputHeight * _inputWidth];
                int index = 0;

                // 按CHW格式排列 (channels, height, width)
                for (int c = 0; c < 3; c++)
                {
                    for (int h = 0; h < _inputHeight; h++)
                    {
                        for (int w = 0; w < _inputWidth; w++)
                        {
                            var pixel = rgb.At<Vec3b>(h, w);
                            
                            if (_modelType == "segmentation")
                            {
                                // 分割模型使用标准化
                                data[index++] = (pixel[c] - _mean[c]) / _std[c];
                            }
                            else
                            {
                                // 检测模型使用简单归一化
                                data[index++] = pixel[c] / 255.0f;
                            }
                        }
                    }
                }

                return data;
            }
            finally
            {
                // 手动释放资源
                mat?.Dispose();
                resized?.Dispose();
                rgb?.Dispose();
            }
        }

        /// <summary>
        /// 后处理推理结果
        /// </summary>
        /// <param name="results">推理结果</param>
        /// <param name="originalWidth">原始图像宽度</param>
        /// <param name="originalHeight">原始图像高度</param>
        /// <returns>结构化结果</returns>
        private Utils.CSharpResult PostprocessResults(IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results, int originalWidth, int originalHeight)
        {
            var sampleResults = new List<Utils.CSharpSampleResult>();
            var objectResults = new List<Utils.CSharpObjectResult>();

            try
            {
                // 获取输出张量
                DisposableNamedOnnxValue firstResult = null;
                foreach (var result in results)
                {
                    firstResult = result;
                    break;
                }
                
                var output = firstResult?.AsTensor<float>();
                if (output == null)
                {
                    _statusCallback?.Invoke("未获取到有效的推理输出");
                    return new Utils.CSharpResult(sampleResults);
                }

                // 解析YOLO格式输出
                var outputData = output.ToArray();
                var outputShape = output.Dimensions.ToArray();

                _statusCallback?.Invoke($"输出形状: [{string.Join(",", outputShape)}]");

                if (outputShape.Length >= 3)
                {
                    int batch = outputShape[0];        // 1
                    int features = outputShape[1];     // 84 (4坐标 + 80类别)
                    int numBoxes = outputShape[2];     // 8400
                    
                    float confidenceThreshold = 0.25f;  // 降低阈值以检测更多对象
                    float scaleX = (float)originalWidth / _inputWidth;
                    float scaleY = (float)originalHeight / _inputHeight;

                    _statusCallback?.Invoke($"检测框数量: {numBoxes}, 特征维度: {features}");

                    // YOLOv8格式: (1, 84, 8400) -> 转置为 (8400, 84)
                    for (int i = 0; i < numBoxes; i++)
                    {
                        // 获取边界框坐标 (前4个特征是坐标)
                        float centerX = outputData[0 * numBoxes + i] * scaleX;  // x
                        float centerY = outputData[1 * numBoxes + i] * scaleY;  // y  
                        float width = outputData[2 * numBoxes + i] * scaleX;    // w
                        float height = outputData[3 * numBoxes + i] * scaleY;   // h

                        // 获取最高概率的类别 (从第5个特征开始是类别概率)
                        int bestClassId = 0;
                        float bestClassScore = 0;
                        
                        for (int j = 4; j < features; j++) // 从第4个索引开始是类别概率
                        {
                            float classScore = outputData[j * numBoxes + i];
                            if (classScore > bestClassScore)
                            {
                                bestClassScore = classScore;
                                bestClassId = j - 4; // 类别索引从4开始，所以减去4
                            }
                        }

                        // YOLOv8没有单独的confidence，直接使用类别概率作为置信度
                        if (bestClassScore > confidenceThreshold)
                        {
                            // 转换为左上角坐标格式
                            float x = centerX - width / 2;
                            float y = centerY - height / 2;

                            // 确保坐标在图像范围内
                            x = Math.Max(0, Math.Min(x, originalWidth - width));
                            y = Math.Max(0, Math.Min(y, originalHeight - height));
                            width = Math.Max(0, Math.Min(width, originalWidth - x));
                            height = Math.Max(0, Math.Min(height, originalHeight - y));

                            // 调试信息
                            if (objectResults.Count < 5) // 只显示前5个检测结果的详细信息
                            {
                                _statusCallback?.Invoke($"检测 {objectResults.Count + 1}: {GetClassName(bestClassId)} 置信度={bestClassScore:F3} 位置=({x:F1},{y:F1},{width:F1},{height:F1})");
                            }

                            var objectResult = new Utils.CSharpObjectResult
                            {
                                CategoryId = bestClassId,
                                CategoryName = GetClassName(bestClassId),
                                Score = bestClassScore,
                                Bbox = new List<double> { x, y, width, height },
                                Area = width * height
                            };

                            objectResults.Add(objectResult);
                        }
                    }
                }

                _statusCallback?.Invoke($"检测到 {objectResults.Count} 个对象");
            }
            catch (Exception ex)
            {
                _statusCallback?.Invoke($"后处理失败: {ex.Message}");
            }

            // 应用非极大值抑制
            var filteredResults = ApplyNMS(objectResults, 0.5f);  // 调整IoU阈值
            
            _statusCallback?.Invoke($"NMS后保留 {filteredResults.Count} 个对象");
            
            var sampleResult = new Utils.CSharpSampleResult(filteredResults);
            sampleResults.Add(sampleResult);

            return new Utils.CSharpResult(sampleResults);
        }

        /// <summary>
        /// 后处理分割模型结果
        /// </summary>
        /// <param name="results">推理结果</param>
        /// <param name="originalWidth">原始图像宽度</param>
        /// <param name="originalHeight">原始图像高度</param>
        /// <returns>结构化结果，包含分割掩码</returns>
        private Utils.CSharpResult PostprocessSegmentationResults(IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results, int originalWidth, int originalHeight)
        {
            var sampleResults = new List<Utils.CSharpSampleResult>();
            var objectResults = new List<Utils.CSharpObjectResult>();

            try
            {
                // 获取输出张量
                DisposableNamedOnnxValue firstResult = null;
                foreach (var result in results)
                {
                    firstResult = result;
                    break;
                }
                
                var output = firstResult?.AsTensor<float>();
                if (output == null)
                {
                    _statusCallback?.Invoke("未获取到有效的推理输出");
                    return new Utils.CSharpResult(sampleResults);
                }

                var outputData = output.ToArray();
                var outputShape = output.Dimensions.ToArray();

                _statusCallback?.Invoke($"分割输出形状: [{string.Join(",", outputShape)}]");

                if (outputShape.Length >= 4)
                {
                    int batch = outputShape[0];         // 1
                    int numClasses = outputShape[1];    // 类别数
                    int outputHeight = outputShape[2];  // 输出高度
                    int outputWidth = outputShape[3];   // 输出宽度
                    
                    float confidenceThreshold = 0.5f;
                    
                    _statusCallback?.Invoke($"分割结果: {numClasses}个类别, 尺寸: {outputWidth}x{outputHeight}");

                    // 创建分割掩码
                    var segmentationMask = CreateSegmentationMask(outputData, numClasses, outputWidth, outputHeight, confidenceThreshold);
                    
                    // 调整到原始图像尺寸
                    var resizedMask = ResizeMask(segmentationMask, originalWidth, originalHeight, outputWidth, outputHeight);
                    
                    // 保存分割掩码供可视化使用
                    _lastSegmentationMask = resizedMask;
                    
                    // 计算统计信息
                    var stats = CalculateSegmentationStats(resizedMask, originalWidth, originalHeight);
                    
                    // 将分割结果转换为检测结果格式
                    foreach (var stat in stats)
                    {
                        var objectResult = new Utils.CSharpObjectResult
                        {
                            CategoryId = stat.ClassId,
                            CategoryName = GetSegmentationClassName(stat.ClassId),
                            Score = stat.Confidence,
                            Bbox = new List<double> { stat.BoundingBox.X, stat.BoundingBox.Y, stat.BoundingBox.Width, stat.BoundingBox.Height },
                            Area = stat.PixelCount
                        };
                        objectResults.Add(objectResult);
                    }
                    
                    _statusCallback?.Invoke($"检测到 {objectResults.Count} 个分割区域");
                }
            }
            catch (Exception ex)
            {
                _statusCallback?.Invoke($"分割后处理失败: {ex.Message}");
            }

            var sampleResult = new Utils.CSharpSampleResult(objectResults);
            sampleResults.Add(sampleResult);

            return new Utils.CSharpResult(sampleResults);
        }

        /// <summary>
        /// 获取类别名称
        /// </summary>
        /// <param name="classId">类别ID</param>
        /// <returns>类别名称</returns>
        private string GetClassName(int classId)
        {
            // COCO数据集的80个类别名称
            string[] cocoClasses = {
                "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
                "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
                "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
                "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
                "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
                "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
                "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
                "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
                "scissors", "teddy bear", "hair drier", "toothbrush"
            };

            return classId >= 0 && classId < cocoClasses.Length ? cocoClasses[classId] : $"class_{classId}";
        }

        /// <summary>
        /// 应用非极大值抑制
        /// </summary>
        /// <param name="objects">检测对象列表</param>
        /// <param name="iouThreshold">IoU阈值</param>
        /// <returns>过滤后的对象列表</returns>
        private List<Utils.CSharpObjectResult> ApplyNMS(List<Utils.CSharpObjectResult> objects, float iouThreshold)
        {
            if (objects.Count == 0) return objects;

            // 按置信度排序
            var sortedObjects = new List<Utils.CSharpObjectResult>(objects);
            sortedObjects.Sort((o1, o2) => o2.Score.CompareTo(o1.Score));
            var keep = new List<Utils.CSharpObjectResult>();

            while (sortedObjects.Count > 0)
            {
                var current = sortedObjects[0];
                keep.Add(current);
                sortedObjects.RemoveAt(0);

                // 移除与当前对象IoU过高的对象
                for (int i = sortedObjects.Count - 1; i >= 0; i--)
                {
                    if (CalculateIoU(current, sortedObjects[i]) > iouThreshold)
                    {
                        sortedObjects.RemoveAt(i);
                    }
                }
            }

            return keep;
        }

        /// <summary>
        /// 计算两个边界框的IoU
        /// </summary>
        /// <param name="box1">边界框1</param>
        /// <param name="box2">边界框2</param>
        /// <returns>IoU值</returns>
        private float CalculateIoU(Utils.CSharpObjectResult box1, Utils.CSharpObjectResult box2)
        {
            var bbox1 = box1.Bbox;
            var bbox2 = box2.Bbox;

            float x1 = Math.Max((float)bbox1[0], (float)bbox2[0]);
            float y1 = Math.Max((float)bbox1[1], (float)bbox2[1]);
            float x2 = Math.Min((float)(bbox1[0] + bbox1[2]), (float)(bbox2[0] + bbox2[2]));
            float y2 = Math.Min((float)(bbox1[1] + bbox1[3]), (float)(bbox2[1] + bbox2[3]));

            if (x2 <= x1 || y2 <= y1) return 0;

            float intersection = (x2 - x1) * (y2 - y1);
            float area1 = (float)(bbox1[2] * bbox1[3]);
            float area2 = (float)(bbox2[2] * bbox2[3]);
            float union = area1 + area2 - intersection;

            return union > 0 ? intersection / union : 0;
        }

        /// <summary>
        /// 创建分割掩码
        /// </summary>
        private int[,] CreateSegmentationMask(float[] output, int numClasses, int width, int height, float threshold)
        {
            var mask = new int[height, width];
            
            for (int y = 0; y < height; y++)
            {
                for (int x = 0; x < width; x++)
                {
                    int maxClassIndex = 0;
                    float maxProb = float.MinValue;
                    
                    // 找到最大概率的类别
                    for (int c = 0; c < numClasses; c++)
                    {
                        int index = c * height * width + y * width + x;
                        if (index < output.Length && output[index] > maxProb)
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
                    
                    mask[y, x] = maxClassIndex;
                }
            }
            
            return mask;
        }

        /// <summary>
        /// 调整掩码尺寸
        /// </summary>
        private int[,] ResizeMask(int[,] mask, int targetWidth, int targetHeight, int sourceWidth, int sourceHeight)
        {
            var resizedMask = new int[targetHeight, targetWidth];
            
            float scaleX = (float)sourceWidth / targetWidth;
            float scaleY = (float)sourceHeight / targetHeight;
            
            for (int y = 0; y < targetHeight; y++)
            {
                for (int x = 0; x < targetWidth; x++)
                {
                    int sourceX = Math.Min((int)(x * scaleX), sourceWidth - 1);
                    int sourceY = Math.Min((int)(y * scaleY), sourceHeight - 1);
                    resizedMask[y, x] = mask[sourceY, sourceX];
                }
            }
            
            return resizedMask;
        }

        /// <summary>
        /// 计算分割统计信息
        /// </summary>
        private List<SegmentationStat> CalculateSegmentationStats(int[,] mask, int width, int height)
        {
            var stats = new List<SegmentationStat>();
            var classPixelCounts = new Dictionary<int, int>();
            var classBounds = new Dictionary<int, BoundingRect>();
            
            // 统计每个类别的像素数量和边界
            for (int y = 0; y < height; y++)
            {
                for (int x = 0; x < width; x++)
                {
                    int classId = mask[y, x];
                    if (classId == 0) continue; // 跳过背景
                    
                    if (!classPixelCounts.ContainsKey(classId))
                    {
                        classPixelCounts[classId] = 0;
                        classBounds[classId] = new BoundingRect { MinX = x, MaxX = x, MinY = y, MaxY = y };
                    }
                    
                    classPixelCounts[classId]++;
                    
                    var bounds = classBounds[classId];
                    bounds.MinX = Math.Min(bounds.MinX, x);
                    bounds.MaxX = Math.Max(bounds.MaxX, x);
                    bounds.MinY = Math.Min(bounds.MinY, y);
                    bounds.MaxY = Math.Max(bounds.MaxY, y);
                    classBounds[classId] = bounds;
                }
            }
            
            // 创建统计结果
            foreach (var kvp in classPixelCounts)
            {
                int classId = kvp.Key;
                int pixelCount = kvp.Value;
                var bounds = classBounds[classId];
                
                float confidence = Math.Min(1.0f, (float)pixelCount / (width * height * 0.01f)); // 简单的置信度计算
                
                stats.Add(new SegmentationStat
                {
                    ClassId = classId,
                    PixelCount = pixelCount,
                    Confidence = confidence,
                    BoundingBox = new BoundingRect
                    {
                        X = bounds.MinX,
                        Y = bounds.MinY,
                        Width = bounds.MaxX - bounds.MinX + 1,
                        Height = bounds.MaxY - bounds.MinY + 1
                    }
                });
            }
            
            return stats;
        }

        /// <summary>
        /// 获取分割类别名称
        /// </summary>
        private string GetSegmentationClassName(int classId)
        {
            // 可以根据具体模型调整类别名称
            switch (classId)
            {
                case 0:
                    return "background";
                case 1:
                    return "target"; // 或者具体的类别名称如"hanjie"
                default:
                    return $"class_{classId}";
            }
        }

        /// <summary>
        /// 创建分割掩码叠加图像
        /// </summary>
        /// <param name="originalImage">原始图像</param>
        /// <param name="alpha">叠加透明度 (0.0-1.0)</param>
        /// <returns>叠加后的图像</returns>
        public Bitmap CreateSegmentationOverlay(Bitmap originalImage, float alpha = 0.6f)
        {
            if (_lastSegmentationMask == null)
            {
                _statusCallback?.Invoke("没有分割结果可用于叠加");
                return new Bitmap(originalImage); // 返回原图副本
            }

            int width = originalImage.Width;
            int height = originalImage.Height;
            var overlayImage = new Bitmap(width, height);

            try
            {
                // 遍历每个像素进行叠加
                for (int y = 0; y < height; y++)
                {
                    for (int x = 0; x < width; x++)
                    {
                        var originalPixel = originalImage.GetPixel(x, y);
                        int classId = _lastSegmentationMask[y, x];

                        if (classId == 0) // 背景区域保持原图
                        {
                            overlayImage.SetPixel(x, y, originalPixel);
                        }
                        else // 分割区域进行叠加
                        {
                            var maskColor = GetSegmentationColor(classId);
                            
                            // 使用alpha混合
                            int r = (int)(originalPixel.R * (1 - alpha) + maskColor.R * alpha);
                            int g = (int)(originalPixel.G * (1 - alpha) + maskColor.G * alpha);
                            int b = (int)(originalPixel.B * (1 - alpha) + maskColor.B * alpha);

                            r = Math.Max(0, Math.Min(255, r));
                            g = Math.Max(0, Math.Min(255, g));
                            b = Math.Max(0, Math.Min(255, b));

                            overlayImage.SetPixel(x, y, Color.FromArgb(r, g, b));
                        }
                    }
                }

                _statusCallback?.Invoke("已创建分割叠加图像");
                return overlayImage;
            }
            catch (Exception ex)
            {
                _statusCallback?.Invoke($"创建叠加图像失败: {ex.Message}");
                overlayImage?.Dispose();
                return new Bitmap(originalImage); // 返回原图副本
            }
        }

        /// <summary>
        /// 获取分割类别的显示颜色
        /// </summary>
        /// <param name="classId">类别 ID</param>
        /// <returns>显示颜色</returns>
        private Color GetSegmentationColor(int classId)
        {
            // 为不同类别分配不同颜色
            switch (classId)
            {
                case 1:
                    return Color.FromArgb(255, 0, 0);   // 红色
                case 2:
                    return Color.FromArgb(0, 255, 0);   // 绿色
                case 3:
                    return Color.FromArgb(0, 0, 255);   // 蓝色
                case 4:
                    return Color.FromArgb(255, 255, 0); // 黄色
                case 5:
                    return Color.FromArgb(255, 0, 255); // 紫色
                case 6:
                    return Color.FromArgb(0, 255, 255); // 青色
                case 7:
                    return Color.FromArgb(255, 165, 0); // 橙色
                case 8:
                    return Color.FromArgb(128, 0, 128); // 紫红色
                default:
                    // 为其他类别生成随机颜色（但保持一致性）
                    var random = new Random(classId * 42); // 使用固定种子保证颜色一致
                    return Color.FromArgb(
                        150 + random.Next(106), // R: 150-255
                        150 + random.Next(106), // G: 150-255
                        150 + random.Next(106)  // B: 150-255
                    );
            }
        }

        public void Dispose()
        {
            if (!_disposed)
            {
                _session?.Dispose();
                _disposed = true;
            }
        }

        // 辅助类和结构
        private class SegmentationStat
        {
            public int ClassId { get; set; }
            public int PixelCount { get; set; }
            public float Confidence { get; set; }
            public BoundingRect BoundingBox { get; set; }
        }

        private struct BoundingRect
        {
            public int X { get; set; }
            public int Y { get; set; }
            public int Width { get; set; }
            public int Height { get; set; }
            public int MinX { get; set; }
            public int MaxX { get; set; }
            public int MinY { get; set; }
            public int MaxY { get; set; }
        }
    }
}