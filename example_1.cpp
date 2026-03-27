//-------------------------------------------------------------------------------------------------
// Intlab Recognition Engines  (https://www.intlab.com)
// IRE API example.
// Copyright(c) ‎2004-2025 Intlab LLC, Kuznetsov Stanislav. All rights reserved.
//-------------------------------------------------------------------------------------------------
// Disclaimer:
// Some implementation detail were omitted or simplified in the example below to make it easier to
// understand, so it is not for direct use in a production code.
//-------------------------------------------------------------------------------------------------

#include <ctime>
#include <iostream>
#include <string>
#include <stdexcept>
#include <vector>
#include <QFile>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonArray>
#include <QDebug>
#include <QTcpServer>
#include <QTcpSocket>
#include <QLocalSocket>
#include <QDir>
#include <QDateTime>
#include <QImage>
#include <QImageReader>
#include <ire/ire_wagon_interface.h>
#include <ire_example/ire_examples.hpp>

// path to image samples
#if defined(PATH_TO_IRE_SAMPLES)
const std::string SAMPLES_PATH = PATH_TO_IRE_SAMPLES;
#else
const std::string SAMPLES_PATH = "../../samples/";
#endif

bool flagPhotoCamera1 = true;
bool flagPhotoCamera2 = true;
bool flagPhotoCamera3 = true;
bool flagPhotoCamera4 = true;
bool flagRecognition = true;
int numberPhoto = 0;
// Image file list to process. All file names must be ANSI-strings
std::vector<std::string> list_of_images{"cam1_1.jpg", "cam1_2.jpg",
                                        "cam1_3.jpg", "cam1_4.jpg",
                                        "cam1_5.jpg"};

const std::string libcfg_json = R"(// ire::tWGN_LibraryConfig
{
  // path to initialization files or empty string
  "path_to_storage" : ""
})";

const std::string epconfig_json = R"( // ire::tWGN_AggregatorConfig
{
  /// aggregator name, mandatory, may be a ""
  "aggregator_uid" : "main surveillance site",
  // license type to input data flow ire::StreamLicenseType
  "lic_type" : "ireVIDEO"
})";

const std::string epsetup_json = R"( // ire::tWGN_AggregatorSetup
{
  /// known number list
  "known_numbers" : ["62079579", "56574791"]
})";

const std::string camcfg_json =
    R"( // Example for ire::tWGN_ImageSourceConfig
{
  // --- Basic Image Source Identification and Setup ---

  // "image_source_uid": A unique identifier for this camera or image stream.
  // This name will be used in results and logs to associate them with this source.
  // It's mandatory but can be an empty string if a unique name is not critical for the use case.
  // Example: "Front_Gate_Camera", "Processing_Lane_1", or ""
  "image_source_uid" : "EntryCamera_North_01",

  "image_source_setup" : { // Describes the properties of the incoming image data.
    // "frame_format": The expected image format. Corresponds to eImageFormat enum.
    //   Common values: "JPG", "RAW_GRAY", "Unknown" (if library should auto-detect or uses a default).
    //   Example: "JPG" for JPEG compressed images.
    "frame_format" : "JPG",

    // "frame_size": The resolution (width 'w' and height 'h') of the input frames in pixels.
    //   This is especially important for RAW_GRAY or if a specific input resolution is expected by the models.
    //   Example: A 1.3MP camera.
    "frame_size" : { "w" : 1920, "h" : 1080 },

    // "roi_rect": Region Of Interest (optional). Defines a specific rectangular area within the
    //   full frame where recognition should be performed. If omitted, the entire frame is processed.
    //   "x", "y": Coordinates of the top-left corner of the ROI.
    //   "w", "h": Width and height of the ROI.
    //   Example: Process the full frame.
    "roi_rect" : { "x" : 0, "y" : 0, "w" : 800, "h" : 576 }
    // Example: Process only the center 640x400 area of the 1280x800 frame.
    // "roi_rect" : { "x" : 320, "y" : 200, "w" : 640, "h" : 400 }
  }, // !image_source_setup

  // --- Recognition Algorithm Parameters ---

  // "recognition_setup": Contains parameters specific to the recognition algorithms
  //   (e.g., character size expectations for OCR-based tasks like WGN or LPR).
  //   The exact fields here will depend on whether this is for tWGN_RecognitionSetup,
  //   tLPR_RecognitionSetup, or tCONTAINER_RecognitionSetup.
  //   The example below is typical for character-based recognition.
  "recognition_setup": {
    // "typical_char_ar": Typical Aspect Ratio (width/height) of a single character.
    //   Helps the algorithm filter and group character candidates. Example: 0.67 for many fonts.
    "typical_char_ar" : 0.67,

    // "typical_char_height_size": Expected typical height of a character in pixels
    //   in the input image (after any scaling defined by image_source_setup or camera calibration).
    //   This is a crucial parameter for optimal detection and recognition.
    "typical_char_height_size" : 80,

    // "min_char_width", "max_char_width": Min/max expected width of a character in pixels.
    "min_char_width" : 30,
    "max_char_width" : 80,

    // "min_char_height", "max_char_height": Min/max expected height of a character in pixels.
    "min_char_height" : 50,
    "max_char_height" : 120
  }, // !recognition_setup

  // --- Inference Execution Configuration (Optional) ---

  // "execution_config": Defines how and where the inference (neural network execution) part
  //   of the recognition process should run. If this entire "execution_config" object is omitted,
  //   the library will default to CPU-only execution with optimized internal settings.
  "execution_config" : {
    // "provider_type": Specifies the preferred type of execution provider for inference.
    //   Value should be a string name from the `eExecutionProviderType` enum.
    //   - "AutoSelect": Library attempts to pick the best available (CUDA > OpenVINO > CPU).
    //   - "CPU": Force inference to run on the CPU.
    //   - "CUDA": Force inference to run on an NVIDIA GPU using CUDA.
    //   - "OpenVINO": Force inference to run using OpenVINO (can target CPU, iGPU, VPU etc.
    //                 specified by `device_unique_identifier`).
    //   Example: Let the library choose the best available.
    "provider_type" : "AutoSelect",

    // "device_unique_identifier": (Optional) A specific device to use for the selected provider_type.
    //   This string is obtained from the IRE_XYZ_GetAvailableExecutionDevices() C API function.
    //   If provider_type is "CPU", this could be "CPU:SYSTEM:0".
    //   If provider_type is "CUDA", this could be "CUDA:PCI_0000_01_00_0".
    //   If provider_type is "OpenVINO", this could be "OV:SYSTEM:GPU.0" or "OV:PCI_0000_00_02_0".
    //   If omitted, the library chooses a default device for the selected provider_type.
    //   Example: To specifically target the first CUDA device on a PCI bus.
    //   "device_unique_identifier": "CUDA:PCI_0000_01_00_0",

    "provider_specific_options" : [ // A list of key-value pairs for advanced tuning.
      {
        // "ire_cpu_num_threads": An IRE library-defined abstract key.
        // Specifies the preferred number of threads for the thread pool, primarily affecting CPU-based operations or CPU fallback.
        // "0" typically means will be used an optimal default (often based on core count).
        // This setting can influence performance even when a GPU is the primary inference target,
        // as some operations might still run on or involve CPU.
        "key": "ire_cpu_num_threads",
        "value": "4" // Example: Use up to 4 CPU threads for Image Source processing.
      },
    ]
  } // !execution_config
})";
bool doesPhotoExist(const QString& photoName) {
    //измененно для QT!!!
    //ДЛЯ ТЕСТА ПРИЛОЖЕНИЯ ИСПОЛЬЗОВАТЬ ../../samples/
    QDir directory("wagon/samples/");

    // Устанавливаем фильтры для поиска изображений
    QStringList filters;
    filters << "*.jpg" << "*.jpeg" << "*.png"; // Добавьте другие форматы по необходимости
    directory.setNameFilters(filters);
    directory.setFilter(QDir::Files);

    // Получаем список файлов в директории
    QStringList files = directory.entryList();

    // Проверяем, существует ли файл с заданным именем
    for (const QString& file : files) {
        if (file.compare(photoName, Qt::CaseInsensitive) == 0) {
            return true; // Файл найден
        }
    }

    return false; // Файл не найден
}
QString extractNumberAndWriteToFile(const QString &jsonString, const QString &filename)
{
   // QString filename = "logs.txt";
    QFile file(filename);
    if (!file.open(QIODevice::Append | QIODevice::Text))
    {
        qDebug() << "Не удалось открыть файл для записи";

    }
    QTextStream out(&file);
    // Преобразуем строку JSON в QJsonDocument
    QJsonParseError parseError;
    QJsonDocument doc = QJsonDocument::fromJson(jsonString.toUtf8(), &parseError);

    if (parseError.error != QJsonParseError::NoError)
    {
        qDebug() << "Ошибка парсинга JSON:" << parseError.errorString();

    }

    if (!doc.isObject())
    {
        qDebug() << "Документ не является объектом";

    }

    QJsonObject rootObj = doc.object();

    // Получаем массив "result"
    QJsonArray resultArray = rootObj.value("result").toArray();


    QString number;
     float numberConfidence = 0;
    // Перебираем каждый объект в массиве
    for (const QJsonValue &value : resultArray)
    {
        if (value.isObject())
        {
            QJsonObject obj = value.toObject();
          number = obj.value("number").toString();
         numberConfidence = obj.value("confidence").toDouble();


        }
    }
    qDebug() <<"данные для файла: "<<number;
    qDebug() <<"Уверенность: "<<numberConfidence;
    if(number !="")
    {
        QString dateTime = QDateTime::currentDateTime().toString("dd.MM.yyyy hh:mm");
       out << '['<<dateTime <<']'<< " "<< number << " Confidence: "<< numberConfidence<< endl;
       file.close();
    }



    if(numberConfidence>0.5)
    {
        return number;
    }
    //  qDebug() <<"Уверенность: "<<numberConfidence;
//    file.close();
    return "Small confidence";
}

int main()
{
    QLocalSocket *socket = new QLocalSocket();
    //   qDebug() << "Сервер запущен на порту 12345";
    // Подключаемся к локальному серверу
       socket->connectToServer("my_ipc_socket_photo");
       if (socket->waitForConnected(1000)) {
           qDebug() << "Соединение успешно!";
           std::cout <<"Connect - true";
       } else {
           std::cout <<"Fail to connet";
           qDebug() << "Fail to connet:" << socket->errorString();
       }
    QString numberVagon;
//    for(int i = 0; i <20; i++)
//    {


  // pointer to the current computing object
  ire_handle_t h_agg         = ire_none_handle;
  ire_handle_t h_img_src_pri = ire_none_handle;
  ire_handle_t h_img_src_sec = ire_none_handle;

  try
  {
    // JSON record generator
    ire_examples::sjson req_json;

    //=======================================================================
    // Initializing the library
    //=======================================================================
    {
      ire_opts_t lib_opts = ire_no_options;
      // initializing the library passing a JSON string terminating null '\0' included.
      auto rc_libint = IRE_WAGON_LibraryInit(libcfg_json.c_str(),
                                             ire_examples::SCU32(libcfg_json.size() + 1), lib_opts);
      std::cout << "WAGON_LibraryInit: " << rc_libint << std::endl;
      IRE_Expects(ire_rc_done == rc_libint);
      // print library state and build info
      ire_examples::IRE_GetRoutineHelper ire_info(IRE_WAGON_GetLastError);
      // read GetLastError for ire_none_handle
      ire_retcode_t rc_info = ire_info.read(ire_none_handle);
      IRE_Expects(ire_rc_done == rc_info);
      std::cout << "Library state and build info:\n"
                << ire_examples::IRE_GetPrint(ire_none_handle, rc_info, ire_info.str()).c_str()
                << std::endl;
    }

    {
      ire_examples::IRE_GetDevicesRoutineHelper ire_info(IRE_WAGON_GetAvailableExecutionDevices);
      // read GetAvailableExecutionDevices
      ire_retcode_t rc_info = ire_info.read(ire_none_handle);
      IRE_Expects(ire_rc_done == rc_info);
      std::cout << "Library available execution devices info:\n"
                << ire_examples::IRE_GetPrint(ire_none_handle, rc_info, ire_info.str()).c_str()
                << std::endl;
    }

    {

      // creating an aggregator instance
      std::cout << "Create Aggregator Instance\n";
      h_agg = IRE_WAGON_CreateAggregator(epconfig_json.c_str(),
                                         ire_examples::SCU32(epconfig_json.size() + 1),
                                         "--name Aggregator");
      std::cout << "WAGON_CreateAggregator: " << h_agg << std::endl;
      IRE_Expects(ire_none_handle != h_agg);
      // setting up known number list
      const auto rc_proc = IRE_WAGON_Setup(h_agg, epsetup_json.c_str(),
                                           ire_examples::SCU32(epsetup_json.size() + 1));
      std::cout << "WAGON_Setup: " << rc_proc << std::endl;
      IRE_Expects(ire_rc_done == rc_proc);

      // In a multiple image source configuration, one of them shall be considered
      // the primary source, others as secondary ones.
      // The master must be the first to be added to the aggregator.

      // connecting primary camera
      std::cout << "Create Primary-Camera Instance\n";
      h_img_src_pri = IRE_WAGON_AddImageSource(h_agg, camcfg_json.c_str(),
                                               ire_examples::SCU32(camcfg_json.size() + 1),
                                               "--name Camera-Pri");
      std::cout << "WAGON_AddImageSource: " << h_img_src_pri << std::endl;
      IRE_Expects(ire_none_handle != h_img_src_pri);

      // connecting secondary camera
      std::cout << "Create Secondary-Camera Instance\n";
      h_img_src_sec = IRE_WAGON_AddImageSource(h_agg, camcfg_json.c_str(),
                                               ire_examples::SCU32(camcfg_json.size() + 1),
                                               "--name Camera-Sec");
      std::cout << "WAGON_AddImageSource: " << h_img_src_sec << std::endl;
      IRE_Expects(ire_none_handle != h_img_src_sec);
    }
    QString folderPath = "../../samples/";  // Укажите путь к папке
      QDir dir(folderPath);

       // Проверяем, существует ли папка
       if (!dir.exists()) {
           qDebug() << "Папка не существует!";
               std::cout << "Papka fail!";
          // return -1;
       }

       // Фильтры для изображений
       QStringList filters;
       filters << "*.jpg" << "*.jpeg" << "*.png" << "*.bmp" << "*.gif";

       // Получаем список файлов с указанными фильтрами
       dir.setNameFilters(filters);
       dir.setFilter(QDir::Files);

       QStringList fileList = dir.entryList();

       // Подсчитываем количество изображений
       int imageCount = fileList.count();
       int numberPhotos = imageCount/5;
       std::cout << "Количество фотографий в папке:" << imageCount << std::endl;


//    for(int i = 0; i <numberPhotos; i++)
while(flagRecognition==true)
       {
    // buffer array for reading into the memory area
    std::vector<uint8_t> image;
    // helper object for reading the result with automatic memory allocation
    ire_examples::IRE_GetRoutineHelper ire_reader(IRE_WAGON_GetResult);
    unsigned int                       cam_indx = 0;
    //=======================================================================
    // Image processing loop
    //=======================================================================
    for (const std::string& image_file : list_of_images)
    {
      // reading the file into the array
      {
        std::cout << "read image data file " << image_file.c_str() << std::endl;
        image.clear();
        ire_examples::file_load_binary(SAMPLES_PATH + image_file, &image);
      }

      // recognizing the current image frame
      // iterating through cameras in this example
      // in real life each camera can be processed in its own thread
      const auto h_xcam = (++cam_indx % 2) ? h_img_src_pri : h_img_src_sec;
      {
        const auto ts = ire_examples::TimeSpec::DemoNow();
        // creating a ImageDataFrame record
        req_json.restart();
        // adding a time stamped table
        req_json("ts", ire_examples::sjson()("tv_sec", ts.tv_sec)("tv_nsec", ts.tv_nsec)());
        // add base64-encoded empty image stub
        std::vector<uint8_t> empty_image_stub;
        req_json.base64("image", empty_image_stub);
        // closing the record to get a request string
        const auto req = req_json.zstr_close();
        // recognition request string  terminating null included
        const auto rc_proc = IRE_WAGON_ProcessBinary(h_xcam, req.first, req.second, image.data(), image.size());
        std::cout << "IRE_WAGON_Process: " << rc_proc << std::endl;
        IRE_Expects((ire_rc_done == rc_proc) || (ire_rc_frame_skipped == rc_proc));
      }
    }
    // creating a synchronization event via optical switch or upon the command from the operator
    // The synchronization request can be partial to return [WAGON_CameraResult]
    // or full to return [WAGON_ConsolidatedResult].
    {
      const auto ts = ire_examples::TimeSpec::DemoNow();
      req_json.restart();
      req_json("ts", ire_examples::sjson()("tv_sec", ts.tv_sec)("tv_nsec", ts.tv_nsec)());
      // passing the object end event
      req_json("event_type", "ObjectEndingPoint");
      const auto req     = req_json.zstr_close();
      const auto rc_proc = IRE_WAGON_Process(h_agg, req.first, req.second);
      std::cout << "IRE_WAGON_Process(Aggregator): " << rc_proc << std::endl;
      IRE_Expects((ire_rc_done == rc_proc) || (ire_rc_frame_skipped == rc_proc));
    }

    //=======================================================================
    // Reading recognition result
    //=======================================================================
    {
      ire_retcode_t rc = ire_reader.read(h_agg);
      // reading the result, even if empty, is assumed read okay
      IRE_Expects((ire_rc_done == rc) || (ire_rc_frame_skipped == rc));
      // output to console
      std::cout << "WAGON_GetResult:\n" << ire_reader.str().c_str() << '\n';
      QString filename = "logs.txt";
     QString jsonString =ire_reader.str().c_str();
         numberVagon = extractNumberAndWriteToFile(jsonString, filename);
         if (numberVagon != "Small confidence")
         {
//             QFile file(filename);
//             if (!file.open(QIODevice::Append | QIODevice::Text))
//             {
//                 qDebug() << "Не удалось открыть файл для записи";

//             }
//             QTextStream out(&file);

             // Преобразуем QString в QByteArray
                 QByteArray byteArray = numberVagon.toUtf8();

                 // Создаем массив char и копируем данные
                 char c_str[50];
                 strcpy(c_str, byteArray.constData()); // Копируем данные
              std::cout <<"Vagon Number:" << c_str;
              std::cout << std::endl;
              // Отправляем номер вагона
              //QString phonoInfo = "../../samples/cam1_1.jpg"+list_of_images[4];
              QFileInfo fileInfo("wagon/samples/"+QString::fromStdString(list_of_images[4]));
                      QDateTime lastModified = fileInfo.lastModified();
                    qDebug() <<"ВРемя создания " <<QString::fromStdString(list_of_images[4]) <<" "<<lastModified.toString("hh:mm:ss");
                 QString numberVagon = lastModified.toString("hh:mm:ss")+";"+c_str;
                 socket->write(numberVagon.toUtf8());
                 socket->flush();


//                  QString dateTime = QDateTime::currentDateTime().toString("dd.MM.yyyy hh:mm");
//                 out << '['<<dateTime <<']'<< " "<< numberVagon << endl;
//                 file.close();
         }



            if(flagPhotoCamera1==true)
            {
                numberPhoto+=5;
                // Изменяем второй элемент (индекс 1)
               list_of_images[0] = "cam1_"+std::to_string(numberPhoto + 1) +".jpg";
               list_of_images[1] = "cam1_"+std::to_string(numberPhoto + 2) +".jpg";
               list_of_images[2] = "cam1_"+std::to_string(numberPhoto + 3) +".jpg";
               list_of_images[3] = "cam1_"+std::to_string(numberPhoto + 4) +".jpg";
               list_of_images[4] = "cam1_"+std::to_string(numberPhoto + 5) +".jpg";
               if (doesPhotoExist(QString::fromStdString(list_of_images[4]))) {
                       qDebug() << "Фотография" << "существует в папке.";
                   } else {
                       qDebug() << "Фотография1"  << "не найдена в папке.";
                       numberPhoto =0;
                       flagPhotoCamera1 = false;
                       list_of_images[0] = "cam2_"+std::to_string(numberPhoto + 1) +".jpg";
                       list_of_images[1] = "cam2_"+std::to_string(numberPhoto + 2) +".jpg";
                       list_of_images[2] = "cam2_"+std::to_string(numberPhoto + 3) +".jpg";
                       list_of_images[3] = "cam2_"+std::to_string(numberPhoto + 4) +".jpg";
                       list_of_images[4] = "cam2_"+std::to_string(numberPhoto + 5) +".jpg";
                   }
            }
            else if(flagPhotoCamera2==true)
            {
                numberPhoto+=5;
                // Изменяем второй элемент (индекс 1)
               list_of_images[0] = "cam2_"+std::to_string(numberPhoto + 1) +".jpg";
               list_of_images[1] = "cam2_"+std::to_string(numberPhoto + 2) +".jpg";
               list_of_images[2] = "cam2_"+std::to_string(numberPhoto + 3) +".jpg";
               list_of_images[3] = "cam2_"+std::to_string(numberPhoto + 4) +".jpg";
               list_of_images[4] = "cam2_"+std::to_string(numberPhoto + 5) +".jpg";
               if (doesPhotoExist(QString::fromStdString(list_of_images[4]))) {
                       qDebug() << "Фотография" << "существует в папке.";
                   } else {
                       qDebug() << "Фотография2" << "не найдена в папке.";
                       numberPhoto =0;
                       flagPhotoCamera2 = false;
                       list_of_images[0] = "cam3_"+std::to_string(numberPhoto + 1) +".jpg";
                       list_of_images[1] = "cam3_"+std::to_string(numberPhoto + 2) +".jpg";
                       list_of_images[2] = "cam3_"+std::to_string(numberPhoto + 3) +".jpg";
                       list_of_images[3] = "cam3_"+std::to_string(numberPhoto + 4) +".jpg";
                       list_of_images[4] = "cam3_"+std::to_string(numberPhoto + 5) +".jpg";
                   }
            }
            else if(flagPhotoCamera3==true)
            {
                numberPhoto+=5;
                // Изменяем второй элемент (индекс 1)
               list_of_images[0] = "cam3_"+std::to_string(numberPhoto + 1) +".jpg";
               list_of_images[1] = "cam3_"+std::to_string(numberPhoto + 2) +".jpg";
               list_of_images[2] = "cam3_"+std::to_string(numberPhoto + 3) +".jpg";
               list_of_images[3] = "cam3_"+std::to_string(numberPhoto + 4) +".jpg";
               list_of_images[4] = "cam3_"+std::to_string(numberPhoto + 5) +".jpg";
               if (doesPhotoExist(QString::fromStdString(list_of_images[4]))) {
                       qDebug() << "Фотография" << "существует в папке.";
                   } else {
                       qDebug() << "Фотография3"  << "не найдена в папке.";
                       numberPhoto =0;
                       flagPhotoCamera3 = false;
                       list_of_images[0] = "cam4_"+std::to_string(numberPhoto + 1) +".jpg";
                       list_of_images[1] = "cam4_"+std::to_string(numberPhoto + 2) +".jpg";
                       list_of_images[2] = "cam4_"+std::to_string(numberPhoto + 3) +".jpg";
                       list_of_images[3] = "cam4_"+std::to_string(numberPhoto + 4) +".jpg";
                       list_of_images[4] = "cam4_"+std::to_string(numberPhoto + 5) +".jpg";
                   }
            }
            else if(flagPhotoCamera4==true)
            {
                numberPhoto+=5;
                // Изменяем второй элемент (индекс 1)
               list_of_images[0] = "cam4_"+std::to_string(numberPhoto + 1) +".jpg";
               list_of_images[1] = "cam4_"+std::to_string(numberPhoto + 2) +".jpg";
               list_of_images[2] = "cam4_"+std::to_string(numberPhoto + 3) +".jpg";
               list_of_images[3] = "cam4_"+std::to_string(numberPhoto + 4) +".jpg";
               list_of_images[4] = "cam4_"+std::to_string(numberPhoto + 5) +".jpg";
               if (doesPhotoExist(QString::fromStdString(list_of_images[4]))) {
                       qDebug() << "Фотография"  << "существует в папке.";
                   } else {
                       qDebug() << "Фотография4 " << QString::fromStdString(list_of_images[4]) << " не найдена в папке.";
                       numberPhoto =0;
                       flagPhotoCamera4 = false;
                       flagRecognition  = false;
//                       const auto rc_instfree = IRE_WAGON_ReleaseAggregator(h_agg);
//                       std::cout << "WAGON_ReleaseAggregator: " << rc_instfree << std::endl;
//                       IRE_Expects(ire_rc_done == rc_instfree);
//                       h_agg         = ire_none_handle;
//                       h_img_src_pri = ire_none_handle;
//                       h_img_src_sec = ire_none_handle;
//                       return 0;
                       break;
                   }
            }

    }

    //=======================================================================
    // Finalizing work with library
    //=======================================================================
    }
    // deleting the aggregator and releasing all its resources
    {
      // to delete the aggregator is enough to automatically delete all image sources added to it
      const auto rc_instfree = IRE_WAGON_ReleaseAggregator(h_agg);
      std::cout << "WAGON_ReleaseAggregator: " << rc_instfree << std::endl;
      IRE_Expects(ire_rc_done == rc_instfree);
      h_agg         = ire_none_handle;
      h_img_src_pri = ire_none_handle;
      h_img_src_sec = ire_none_handle;
    }


    // Return Done.
    //return 0;

  }
  catch (ire_examples::IRE_Exception& ex)
  {
      QString filename = "logs.txt";
       QFile file(filename);
       if (!file.open(QIODevice::Append | QIODevice::Text))
       {
           qDebug() << "Не удалось открыть файл для записи";

       }
       QTextStream out(&file);
       QString dateTime = QDateTime::currentDateTime().toString("dd.MM.yyyy hh:mm");


    std::cerr << "\n======================================================================\n";
    std::cerr << "\nERROR(IRE_exception):\n" << ex.what() << "\n\n";

    //=======================================================================
    // Gathering IRE library error information
    //=======================================================================
    ire_handle_t h;
    // helper object to read the result with automatic memory allocation
    ire_examples::IRE_GetRoutineHelper ire_err(IRE_WAGON_GetLastError);
    // aggregator error
    if (h = h_agg, h != ire_none_handle)
    {
      ire_retcode_t rc = ire_err.read(h);
      std::cerr << "GetLastError for " << ire_examples::IRE_GetPrint(h, rc, ire_err.str()).c_str()
                << std::endl;

      out << '['<<dateTime <<']'<< " "<< "GetLastError for " << ire_examples::IRE_GetPrint(h, rc, ire_err.str()).c_str()
          << endl;
     // file.close();
    }
    // image source error
    if (h = h_img_src_pri, h != ire_none_handle)
    {
      ire_retcode_t rc = ire_err.read(h);
      std::cerr << "GetLastError for " << ire_examples::IRE_GetPrint(h, rc, ire_err.str()).c_str()
                << std::endl;
      out << '['<<dateTime <<']'<< " " << "GetLastError for " << ire_examples::IRE_GetPrint(h, rc, ire_err.str()).c_str()
          << endl;
     // file.close();
    }
    if (h = h_img_src_sec, h != ire_none_handle)
    {
      ire_retcode_t rc = ire_err.read(h);
      std::cerr << "GetLastError for " << ire_examples::IRE_GetPrint(h, rc, ire_err.str()).c_str()
                << std::endl;
      out << '['<<dateTime <<']'<< " " << "GetLastError for " << ire_examples::IRE_GetPrint(h, rc, ire_err.str()).c_str()
          << endl;
    //  file.close();
    }
    // library error
    if (h = ire_none_handle, true)
    {
      ire_retcode_t rc = ire_err.read(h);
      std::cerr << "GetLastError for " << ire_examples::IRE_GetPrint(h, rc, ire_err.str()).c_str()
                << std::endl;
      out << '['<<dateTime <<']'<< " " << "GetLastError for " << ire_examples::IRE_GetPrint(h, rc, ire_err.str()).c_str()
          << endl;
     // file.close();
    }
    if (file.isOpen()) {
        file.close();
    }

    return -1;
  }
  catch (std::exception& ex)
  {

    std::cerr << "\n\nERROR(unhandled exception): " << ex.what() << std::endl;
    QString errorMessage = "ERROR(unhandled exception): ";
    errorMessage+=ex.what();
    QString filename = "logs.txt";
     QFile file(filename);
     if (!file.open(QIODevice::Append | QIODevice::Text))
     {
         qDebug() << "Не удалось открыть файл для записи";

     }
     QTextStream out(&file);
     QString dateTime = QDateTime::currentDateTime().toString("dd.MM.yyyy hh:mm");
    out << '['<<dateTime <<']'<< " "<<  errorMessage<< endl;
    file.close();
  }
  // Closing IRE library
  {
    const auto rc_libfree = IRE_WAGON_LibraryFree();
    std::cout << "WAGON_LibraryFree: " << rc_libfree << std::endl;

     IRE_Expects(ire_rc_done == rc_libfree);
  }
   socket->disconnectFromServer();
  // Unhandled error?
  return 0;

}
