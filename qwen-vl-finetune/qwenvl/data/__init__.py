import re

# Define placeholders for dataset paths
CAMBRIAN_737K = {
    "annotation_path": "PATH_TO_CAMBRIAN_737K_ANNOTATION",
    "data_path": "",
}

CAMBRIAN_737K_PACK = {
    "annotation_path": f"PATH_TO_CAMBRIAN_737K_ANNOTATION_PACKED",
    "data_path": f"",
}

MP_DOC = {
    "annotation_path": "PATH_TO_MP_DOC_ANNOTATION",
    "data_path": "PATH_TO_MP_DOC_DATA",
}

CLEVR_MC = {
    "annotation_path": "PATH_TO_CLEVR_MC_ANNOTATION",
    "data_path": "PATH_TO_CLEVR_MC_DATA",
}

VIDEOCHATGPT = {
    "annotation_path": "PATH_TO_VIDEOCHATGPT_ANNOTATION",
    "data_path": "PATH_TO_VIDEOCHATGPT_DATA",
}

MGROUNDING_630K = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/MGrounding-630k/MGrounding-630k.json",
    "data_path": "/home/zhuyousong/zhengsr/dataset/MGrounding-630k/home/liyou/opensource_datasets",
}

STAR = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/STAR/processed/train_format.json",
    "data_path": "/home/zhuyousong/zhengsr/dataset/STAR/dumped_frames",
}

EGO4D = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/Ego-Exo4D/processed/train_format.json",
    "data_path": "/home/zhuyousong/zhengsr/dataset/Ego-Exo4D/processed/images",
}

MVTRACK = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/MVTrack/processed/train_format.json",
    "data_path": "/home/zhuyousong/zhengsr/dataset/MVTrack/MVTrack",
}

D3 = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/D3/processed/train_format.json",
    "data_path": "/home/zhuyousong/zhengsr/dataset/D3/d3_images",
}

REFCOCO_ADD = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/refcoco/all_train_format.json",
    "data_path": "/home/zhuyousong/yufeizhan/coco/train2017",
}

GREFCOCO_SINGLEOBJ = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/GRefCOCO/processed/single_target_train_format.json",
    "data_path": "/home/zhuyousong/yufeizhan/coco/train2017",
}

GREFCOCO_MULTIOBJ = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/GRefCOCO/processed/multi_target_train_format.json",
    "data_path": "/home/zhuyousong/yufeizhan/coco/train2017",
}

ODINW = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/odinw/odinw13_train_format.json",
    "data_path": "/home/zhuyousong/yufeizhan/dataset/odinw/data",
}

COCO_RETRIEVAL = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/coco/processed/retrieval_train_format.json",
    "data_path": "/home/zhuyousong/yufeizhan/coco/train2017",
}

COCO_COMMON = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/coco/processed/common_train_format.json",
    "data_path": "/home/zhuyousong/yufeizhan/coco/train2017",
}

M4_INSTRUCT = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/M4-Instruct-Data/processed/train_format.json",
    "data_path": "/home/zhuyousong/zhengsr/dataset/M4-Instruct-Data",
}

MG_Diff_ACTIVE_DIRECT = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/MGrounding-630k/reformat/diff_grounding_sampled_5000_direct.json",
    "data_path": "/home/zhuyousong/zhengsr/dataset/MGrounding-630k/home/liyou/opensource_datasets",
}

MG_GG_ACTIVE_DIRECT = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/MGrounding-630k/reformat/group_grounding_sampled_5000_direct.json",
    "data_path": "/home/zhuyousong/zhengsr/dataset/MGrounding-630k/home/liyou/opensource_datasets",
}

MG_OT_ACTIVE_DIRECT = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/MGrounding-630k/reformat/object_tracking_sampled_5000_direct.json",
    "data_path": "/home/zhuyousong/zhengsr/dataset/MGrounding-630k/home/liyou/opensource_datasets",
}

MG_REFER_ACTIVE_DIRECT = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/MGrounding-630k/reformat/refer_grounding_sampled_5000_direct.json",
    "data_path": "/home/zhuyousong/zhengsr/dataset/MGrounding-630k/home/liyou/opensource_datasets",
}

MG_REGION_ACTIVE_DIRECT = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/MGrounding-630k/reformat/region_locating_sampled_5000_direct.json",
    "data_path": "/home/zhuyousong/zhengsr/dataset/MGrounding-630k/home/liyou/opensource_datasets",
}

MG_COMMON_ACTIVE_DIRECT = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/MGrounding-630k/reformat/common_object_sampled_5000_direct.json",
    "data_path": "/home/zhuyousong/zhengsr/dataset/MGrounding-630k/home/liyou/opensource_datasets",
}

MGROUNDING_630K_COT = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/UniVG-R1-data/stage1_cotsft_mg_simplecot.json",
    "data_path": "/home/zhuyousong/zhengsr/dataset/MGrounding-630k/home/liyou/opensource_datasets",
}

MGROUNDING_630K_COT_NOPROMPT = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/UniVG-R1-data/stage1_cotsft_mg_simplecot_noprompt_addimageidx.json",
    "data_path": "/home/zhuyousong/zhengsr/dataset/MGrounding-630k/home/liyou/opensource_datasets",
}

MGROUNDING_630K_COT_NOPROMPT_NOIMAGEIDX = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/UniVG-R1-data/stage1_cotsft_mg_simplecot_noprompt.json",
    "data_path": "/home/zhuyousong/zhengsr/dataset/MGrounding-630k/home/liyou/opensource_datasets",
}

MGROUNDING_630K_ACTIVE_COT = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/UniVG-R1-data/stage1_cotsft_mg_reformat.json",
    "data_path": "/home/zhuyousong/zhengsr/dataset/MGrounding-630k/home/liyou/opensource_datasets",
}

MGROUNDING_630K_DIRECT = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/UniVG-R1-data/stage1_cotsft_mg_simpledirect_addimageidx.json",
    "data_path": "/home/zhuyousong/zhengsr/dataset/MGrounding-630k/home/liyou/opensource_datasets",
}

MGROUNDING_630K_DIRECT_NOIMAGEIDX = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/UniVG-R1-data/stage1_cotsft_mg_simpledirect.json",
    "data_path": "/home/zhuyousong/zhengsr/dataset/MGrounding-630k/home/liyou/opensource_datasets",
}

MGROUNDING_630K_ACTIVE_DIRECT = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/UniVG-R1-data/stage1_cotsft_mg_activedirect.json",
    "data_path": "/home/zhuyousong/zhengsr/dataset/MGrounding-630k/home/liyou/opensource_datasets",
}

REFCOCO_ACTIVE_DIRECT = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/UniVG-R1-data/stage1_cotsft_refcoco_reformat.json",
    "data_path": "/home/zhuyousong/yufeizhan/coco/train2017",
}

REFCOCO_DIRECT = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/UniVG-R1-data/stage1_cotsft_refcoco_simpledirect_addimageidx.json",
    "data_path": "/home/zhuyousong/yufeizhan/coco/train2017",
}

REFCOCO_DIRECT_NOIMAGEIDX = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/UniVG-R1-data/stage1_cotsft_refcoco_simpledirect.json",
    "data_path": "/home/zhuyousong/yufeizhan/coco/train2017",
}

STAR_ACTIVE_DIRECT = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/STAR/processed/train_direct_format.json",
    "data_path": "/home/zhuyousong/zhengsr/dataset/STAR/dumped_frames",
}

EGO4D_ACTIVE_DIRECT = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/Ego-Exo4D/processed/train_direct_format.json",
    "data_path": "/home/zhuyousong/zhengsr/dataset/Ego-Exo4D/processed/images",
}

MVTRACK_ACTIVE_DIRECT = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/MVTrack/processed/train_direct_format.json",
    "data_path": "/home/zhuyousong/zhengsr/dataset/MVTrack/MVTrack",
}

D3_ACTIVE_DIRECT = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/D3/processed/train_direct_format.json",
    "data_path": "/home/zhuyousong/zhengsr/dataset/D3/d3_images",
}




MGROUNDING_630K_COT_NOPROMPT_QWEN25 = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/UniVG-R1-data/processed/stage1_sft_qwen25/stage1_cotsft_mg_simplecot_noprompt_addimageidx.json",
    "data_path": "/home/zhuyousong/zhengsr/dataset/MGrounding-630k/home/liyou/opensource_datasets",
}

MGROUNDING_630K_DIRECT_QWEN25 = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/UniVG-R1-data/processed/stage1_sft_qwen25/stage1_cotsft_mg_simpledirect_addimageidx.json",
    "data_path": "/home/zhuyousong/zhengsr/dataset/MGrounding-630k/home/liyou/opensource_datasets",
}

REFCOCO_DIRECT_QWEN25 = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/UniVG-R1-data/processed/stage1_sft_qwen25/stage1_cotsft_refcoco_simpledirect_addimageidx.json",
    "data_path": "/home/zhuyousong/yufeizhan/coco/train2017",
}

STAR_QWEN25 = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/STAR/processed/train_format_qwen25.json",
    "data_path": "/home/zhuyousong/zhengsr/dataset/STAR/dumped_frames",
}

EGO4D_QWEN25 = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/Ego-Exo4D/processed/train_format_qwen25.json",
    "data_path": "/home/zhuyousong/zhengsr/dataset/Ego-Exo4D/processed/images",
}

MVTRACK_QWEN25 = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/MVTrack/processed/train_format_qwen25.json",
    "data_path": "/home/zhuyousong/zhengsr/dataset/MVTrack/MVTrack",
}

D3_QWEN25 = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/D3/processed/train_format_qwen25.json",
    "data_path": "/home/zhuyousong/zhengsr/dataset/D3/d3_images",
}

ODINW_QWEN25 = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/odinw/odinw13_train_format_qwen25.json",
    "data_path": "/home/zhuyousong/yufeizhan/dataset/odinw/data",
}

COCO_RETRIEVAL_QWEN25 = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/coco/processed/retrieval_train_format_qwen25.json",
    "data_path": "/home/zhuyousong/yufeizhan/coco/train2017",
}

COCO_COMMON_QWEN25 = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/coco/processed/common_train_format_qwen25.json",
    "data_path": "/home/zhuyousong/yufeizhan/coco/train2017",
}



#------------------------------video-----------------------------

FRAMETHINKER = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/FrameThinker/SFT_modifypath.json",
    "data_path": "/home/zhuyousong/zhengsr/dataset/FrameThinker",
}

LONGVIDEO_REASON_TOOL_COT = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/LongVideo-Reason/processed/train_format/train_filter_over_10minutes_unanswerable_singlepath_prompttimestamp_repeatfiltered.json",
    "data_path": "/home/zhuyousong/zhengsr/dataset/LongVideo-Reason/,/videos",
    "data_type": "Video_Tool"
}

REWATCH = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/ReWatch/processed/sft_train_format/cot_train.json",
    "data_path": "",
    "data_type": "Video_Tool"
}

TWV_TOOL_LONGVIDEO = {
    "annotation_path": "/home/zhuyousong/zhengsr/dataset/MultiTaskVideoReasoning/MTVR_Tool_CoT/longvideo-reason_actionformat.json",
    "data_path": "",
    "data_type": "Video_Tool"
}

VIDEO_R1_VIDEO_TEXT_COT = {
    "annotation_path": "/home/zhuyousong/zhengsr/project/grounded-rl/data_process/process_sft_data/output/video_r1_cotsft_165k_video.json",
    "data_path": "/home/zhuyousong/zhengsr/dataset/Video-R1-data",
    "data_type": "Video_Tool"
}
VIDEO_R1_IMAGE_TEXT_COT = {
    "annotation_path": "/home/zhuyousong/zhengsr/project/grounded-rl/data_process/process_sft_data/output/video_r1_cotsft_165k_image.json",
    "data_path": "/home/zhuyousong/zhengsr/dataset/Video-R1-data",
}

LONGVIDEO_REASON_TEXT_COT = {
    "annotation_path": "/softhome/zhengshurong/data/project/Video-Grounded-RL/data_process/process_sft_data/output/longvideoreason_sft.json",
    "data_path": "/softhome/zhengshurong/data/dataset/LongVideo-Reason_videos",
    "data_type": "Video_Tool"
}

REWATCH_TEXT_COT = {
    "annotation_path": "/home/zhuyousong/zhengsr/project/grounded-rl/data_process/process_sft_data/output/rewatch_r1_sft.json",
    "data_path": "",
    "data_type": "Video_Tool"
}

VIDEO_R1_VIDEO_TEXT_COT_USERPROMPT = {
    "annotation_path": "/home/zhuyousong/zhengsr/project/grounded-rl/data_process/process_sft_data/output/video_r1_cotsft_165k_video_userprompt.json",
    "data_path": "/home/zhuyousong/zhengsr/dataset/Video-R1-data",
    "data_type": "Video_Tool"
}
VIDEO_R1_IMAGE_TEXT_COT_USERPROMPT = {
    "annotation_path": "/home/zhuyousong/zhengsr/project/grounded-rl/data_process/process_sft_data/output/video_r1_cotsft_165k_image_userprompt.json",
    "data_path": "/home/zhuyousong/zhengsr/dataset/Video-R1-data",
}

LONGVIDEO_REASON_TEXT_COT_USERPROMPT = {
    "annotation_path": "/home/zhuyousong/zhengsr/project/grounded-rl/data_process/process_sft_data/output/longvideoreason_sft_userprompt.json",
    "data_path": "/home/zhuyousong/zhengsr/dataset/LongVideo-Reason/,/videos",
    "data_type": "Video_Tool"
}

REWATCH_TEXT_COT_USERPROMPT = {
    "annotation_path": "/home/zhuyousong/zhengsr/project/grounded-rl/data_process/process_sft_data/output/rewatch_r1_sft_userprompt.json",
    "data_path": "",
    "data_type": "Video_Tool"
}

VIDEO_R1_VIDEO_TEXT_COT_USERPROMPT_VIDEOFIRST = {
    "annotation_path": "/softhome/zhengshurong/data/project/Video-Grounded-RL/data_process/process_sft_data/output/video_r1_cotsft_165k_video_userprompt_videofirst_fps.json",
    "data_path": "/softhome/zhengshurong/data/dataset/Video-R1-data",
    "data_type": "Video_Tool"
}
VIDEO_R1_IMAGE_TEXT_COT_USERPROMPT_IMAGEFIRST = {
    "annotation_path": "/softhome/zhengshurong/data/project/Video-Grounded-RL/data_process/process_sft_data/output/video_r1_cotsft_165k_image_userprompt_imagefirst.json",
    "data_path": "/softhome/zhengshurong/data/dataset/Video-R1-data",
}

LONGVIDEO_REASON_TEXT_COT_USERPROMPT_VIDEOFIRST = {
    "annotation_path": "/softhome/zhengshurong/data/project/Video-Grounded-RL/data_process/process_sft_data/output/longvideoreason_sft_userprompt_videofirst_fps.json",
    "data_path": "/softhome/zhengshurong/data/dataset/LongVideo-Reason_videos",
    "data_type": "Video_Tool"
}

REWATCH_TEXT_COT_USERPROMPT_VIDEOFIRST = {
    "annotation_path": "/softhome/zhengshurong/data/project/Video-Grounded-RL/data_process/process_sft_data/output/rewatch_r1_sft_userprompt_videofirst_fps.json",
    "data_path": "",
    "data_type": "Video_Tool"
}

CONAN_COT_SINGLETURN_USERPROMPT_VIDEOFIRST = {
    "annotation_path": "/softhome/zhengshurong/data/project/Video-Grounded-RL/data_process/process_sft_data/output/conan_cot_singleturn_25k_userprompt_videofirst.json",
    "data_path": "/softhome/zhengshurong/data/dataset/Conan-91k",
    "data_type": "Video_Tool"
}

CONAN_COT_SINGLETURN_IMAGEFORMAT = {
    "annotation_path": "/softhome/zhengshurong/data/project/Video-Grounded-RL/data_process/process_sft_data/output/conan_cot_singleturn_25k_imageformat.json",
    "data_path": "/softhome/zhengshurong/data/dataset/Conan-91k",
}

CONAN_COT_IMAGEFORMAT = {
    "annotation_path": "/softhome/zhengshurong/data/project/Video-Grounded-RL/data_process/process_sft_data/output/conan_cot_60k_imageformat.json",
    "data_path": "/softhome/zhengshurong/data/dataset/Conan-91k",
}

OPENO3VIDEO_STGR_SINGLETURN = {
    "annotation_path": "/softhome/zhengshurong/data/project/Video-Grounded-RL/data_process/process_sft_data/output/openo3video_stgr_sft_single_turn.json",
    "data_path": "/softhome/zhengshurong/data/dataset/Open-o3-Video/videos",
    "data_type": "Video_Tool"
}

VIDEOESPRESSO_STGR_SINGLETURN = {
    "annotation_path": "/softhome/zhengshurong/data/project/Video-Grounded-RL/data_process/process_sft_data/output/videoespresso_sft_exclude_Storystream.json",
    "data_path": "/softhome/zhengshurong/data/dataset/VideoEspresso_train_video/home/work/hsh/MLLM_data",
    "data_type": "Video_Tool"
}

SELF_LONGVIDEOREASON_MULTITURN_REWATCHCOT = {
    "annotation_path": "/softhome/zhengshurong/data/project/Video-Grounded-RL/data_process/process_sft_data/output/longvideoreason_multiturn_3k_validtimestamp_noduplicate_checkanswer.json",
    "data_path": "/softhome/zhengshurong/data/dataset/LongVideo-Reason_videos/longvila_videos",
    "data_type": "Video_Tool"
}

SELF_LONGVIDEOREASON_MULTITURN = {
    "annotation_path": "/softhome/zhengshurong/data/project/Video-Grounded-RL/data_process/process_sft_data/output/longvideoreason_multiturn_5k3_validtimestamp_noduplicate_checkanswer.json",
    "data_path": "/softhome/zhengshurong/data/dataset/LongVideo-Reason_videos/longvila_videos",
    "data_type": "Video_Tool"
}

SELF_LONGVIDEOREASON_MULTITURN_ABSCOORD = {
    "annotation_path": "/softhome/zhengshurong/data/project/Video-Grounded-RL/data_process/process_sft_data/output/longvideoreason_multiturn_5k3_validtimestamp_noduplicate_checkanswer.json",
    "data_path": "/softhome/zhengshurong/data/dataset/LongVideo-Reason_videos/longvila_videos",
    "data_type": "Video_Tool_AbsCoord"
}

SELF_LONGVIDEOREASON_CAPTION = {
    "annotation_path": "/softhome/zhengshurong/data/project/Video-Grounded-RL/data_process/process_sft_data/output/longvideoreason_caption_sft.json",
    "data_path": "/softhome/zhengshurong/data/dataset/LongVideo-Reason_videos/longvila_videos",
    "data_type": "Video_Tool"
}

SELF_HOLMES_MULTITURN = {
    "annotation_path": "/softhome/zhengshurong/data/project/Video-Grounded-RL/data_process/process_sft_data/output/holmes_sft_twoturn_v4_validtimestamp_noduplicate_checkanswer.json",
    "data_path": "/softhome/zhengshurong/data/dataset/Video-Holmes/videos_cropped",
    "data_type": "Video_Tool"
}

SELF_HOLMES_MULTITURN_ABSCOORD = {
    "annotation_path": "/softhome/zhengshurong/data/project/Video-Grounded-RL/data_process/process_sft_data/output/holmes_sft_twoturn_v4_validtimestamp_noduplicate_checkanswer.json",
    "data_path": "/softhome/zhengshurong/data/dataset/Video-Holmes/videos_cropped",
    "data_type": "Video_Tool_AbsCoord"
}

SELF_HOLMES_CAPTION = {
    "annotation_path": "/softhome/zhengshurong/data/project/Video-Grounded-RL/data_process/process_sft_data/output/holmes_caption_sft.json",
    "data_path": "/softhome/zhengshurong/data/dataset/Video-Holmes/videos_cropped",
    "data_type": "Video_Tool"
}

SELF_HOLMES_DIRECT = {
    "annotation_path": "/softhome/zhengshurong/data/project/Video-Grounded-RL/data_process/process_sft_data/output/holmes_sft_direct_answer.json",
    "data_path": "/softhome/zhengshurong/data/dataset/Video-Holmes/videos_cropped",
    "data_type": "Video_Tool"
}

SELF_HOLMES_SINGLETURN = {
    "annotation_path": "/softhome/zhengshurong/data/project/Video-Grounded-RL/data_process/process_sft_data/output/holmes_sft_single_turn_cot.json",
    "data_path": "/softhome/zhengshurong/data/dataset/Video-Holmes/videos_cropped",
    "data_type": "Video_Tool"
}

SELF_HOLMES_MULTITURN_NOSPATIAL = {
    "annotation_path": "/softhome/zhengshurong/data/project/Video-Grounded-RL/data_process/process_sft_data/output/holmes_sft_twoturn_v4_no_spatial.json",
    "data_path": "/softhome/zhengshurong/data/dataset/Video-Holmes/videos_cropped",
    "data_type": "Video_Tool"
}

LONGVT_TVG_MULTITURN = {
    "annotation_path": "/softhome/zhengshurong/data/project/Video-Grounded-RL/data_process/process_sft_data/output/longvt_sft_tvg_6k3.json",
    "data_path": "/softhome/zhengshurong/data/dataset/LongVT-Source/tvg",
    "data_type": "Video_Tool"
}

LONGVT_TVG_MULTITURN_SPATIAL = {
    "annotation_path": "/softhome/zhengshurong/data/project/Video-Grounded-RL/data_process/process_sft_data/output/longvt_sft_tvg_1k5_spatial_multiturn.json",
    "data_path": "/softhome/zhengshurong/data/dataset/LongVT-Source/tvg",
    "data_type": "Video_Tool"
}

data_dict = {
    "cambrian_737k": CAMBRIAN_737K,
    "cambrian_737k_pack": CAMBRIAN_737K_PACK,
    "mp_doc": MP_DOC,
    "clevr_mc": CLEVR_MC,
    "videochatgpt": VIDEOCHATGPT,
    "mgrounding-630k": MGROUNDING_630K,
    "star": STAR,
    "ego4d": EGO4D,
    "mvtrack": MVTRACK,
    "d3": D3,
    "refcoco_add": REFCOCO_ADD,
    "grefcoco_singleobj": GREFCOCO_SINGLEOBJ,
    "grefcoco_multiobj": GREFCOCO_MULTIOBJ,
    "odinw": ODINW,
    "coco_retrieval": COCO_RETRIEVAL,
    "coco_common": COCO_COMMON,
    "m4_instruct": M4_INSTRUCT,
    "mg_diff_active_direct": MG_Diff_ACTIVE_DIRECT,
    "mg_common_active_direct": MG_COMMON_ACTIVE_DIRECT,
    "mg_gg_active_direct": MG_GG_ACTIVE_DIRECT,
    "mg_ot_active_direct": MG_OT_ACTIVE_DIRECT,
    "mg_refer_active_direct": MG_REFER_ACTIVE_DIRECT,
    "mg_region_active_direct": MG_REGION_ACTIVE_DIRECT,
    "mgrounding-active_cot": MGROUNDING_630K_ACTIVE_COT,
    "mgrounding-cot": MGROUNDING_630K_COT,
    "mgrounding-cot_noprompt": MGROUNDING_630K_COT_NOPROMPT,
    "mgrounding-cot_noprompt_noimageidx": MGROUNDING_630K_COT_NOPROMPT_NOIMAGEIDX,
    "mgrounding-direct": MGROUNDING_630K_DIRECT,
    "mgrounding-direct_noimageidx": MGROUNDING_630K_DIRECT_NOIMAGEIDX,
    "mgrounding-active_direct": MGROUNDING_630K_ACTIVE_DIRECT,
    "refcoco_direct": REFCOCO_DIRECT,
    "refcoco_direct_noimageidx": REFCOCO_DIRECT_NOIMAGEIDX,
    "refcoco_active_direct": REFCOCO_ACTIVE_DIRECT,
    "star_active_direct": STAR_ACTIVE_DIRECT,
    "ego4d_active_direct": EGO4D_ACTIVE_DIRECT,
    "mvtrack_active_direct": MVTRACK_ACTIVE_DIRECT,
    "d3_active_direct": D3_ACTIVE_DIRECT,
    
    "mgrounding-cot_noprompt_qwen25": MGROUNDING_630K_COT_NOPROMPT_QWEN25,
    "mgrounding-direct_qwen25": MGROUNDING_630K_DIRECT_QWEN25,
    "refcoco_direct_qwen25": REFCOCO_DIRECT_QWEN25,
    "star_qwen25": STAR_QWEN25,
    "ego4d_qwen25": EGO4D_QWEN25,
    "mvtrack_qwen25": MVTRACK_QWEN25,
    "d3_qwen25": D3_QWEN25,
    "odinw_qwen25": ODINW_QWEN25,
    "coco_retrieval_qwen25": COCO_RETRIEVAL_QWEN25,
    "coco_common_qwen25": COCO_COMMON_QWEN25,

    "framethinker": FRAMETHINKER,

    "longvideo_reason_tool_cot": LONGVIDEO_REASON_TOOL_COT,
    "rewatch": REWATCH,
    "twv_tool_longvideo": TWV_TOOL_LONGVIDEO,
    
    "video_r1_video_text_cot": VIDEO_R1_VIDEO_TEXT_COT,
    "video_r1_image_text_cot": VIDEO_R1_IMAGE_TEXT_COT,
    "longvideo_reason_text_cot": LONGVIDEO_REASON_TEXT_COT,
    "rewatch_text_cot": REWATCH_TEXT_COT,
    "video_r1_video_text_cot_userprompt": VIDEO_R1_VIDEO_TEXT_COT_USERPROMPT,
    "video_r1_image_text_cot_userprompt": VIDEO_R1_IMAGE_TEXT_COT_USERPROMPT,
    "longvideo_reason_text_cot_userprompt": LONGVIDEO_REASON_TEXT_COT_USERPROMPT,
    "rewatch_text_cot_userprompt": REWATCH_TEXT_COT_USERPROMPT,
    "video_r1_video_text_cot_userprompt_videofirst": VIDEO_R1_VIDEO_TEXT_COT_USERPROMPT_VIDEOFIRST,
    "video_r1_image_text_cot_userprompt_imagefirst": VIDEO_R1_IMAGE_TEXT_COT_USERPROMPT_IMAGEFIRST,
    "longvideo_reason_text_cot_userprompt_videofirst": LONGVIDEO_REASON_TEXT_COT_USERPROMPT_VIDEOFIRST,
    "rewatch_text_cot_userprompt_videofirst": REWATCH_TEXT_COT_USERPROMPT_VIDEOFIRST,
    "conan_cot_singleturn_userprompt_videofirst": CONAN_COT_SINGLETURN_USERPROMPT_VIDEOFIRST,
    "conan_cot_singleturn_imageformat": CONAN_COT_SINGLETURN_IMAGEFORMAT,
    "conan_cot_imageformat": CONAN_COT_IMAGEFORMAT,

    "openo3video_stgr_singleturn": OPENO3VIDEO_STGR_SINGLETURN,
    "videoespresso_stgr_singleturn": VIDEOESPRESSO_STGR_SINGLETURN,

    "self_longvideoreason_multiturn_rewatchcot": SELF_LONGVIDEOREASON_MULTITURN_REWATCHCOT,
    "self_longvideoreason_multiturn": SELF_LONGVIDEOREASON_MULTITURN,
    "self_longvideoreason_multiturn_abscoord": SELF_LONGVIDEOREASON_MULTITURN_ABSCOORD,
    "self_longvideoreason_caption": SELF_LONGVIDEOREASON_CAPTION,
    "self_holmes_multiturn": SELF_HOLMES_MULTITURN,
    "self_holmes_multiturn_abscoord": SELF_HOLMES_MULTITURN_ABSCOORD,
    "self_holmes_caption": SELF_HOLMES_CAPTION,
    "self_holmes_direct": SELF_HOLMES_DIRECT,
    "self_holmes_singleturn": SELF_HOLMES_SINGLETURN,
    "self_holmes_multiturn_nospatial": SELF_HOLMES_MULTITURN_NOSPATIAL,
    "longvt_tvg_multiturn": LONGVT_TVG_MULTITURN,
    "longvt_tvg_multiturn_spatial": LONGVT_TVG_MULTITURN_SPATIAL,

}


def parse_sampling_rate(dataset_name):
    match = re.search(r"%(\d+)$", dataset_name)
    if match:
        return int(match.group(1)) / 100.0
    return 1.0


def data_list(dataset_names):
    config_list = []
    for dataset_name in dataset_names:
        sampling_rate = parse_sampling_rate(dataset_name)
        dataset_name = re.sub(r"%(\d+)$", "", dataset_name)
        if dataset_name in data_dict.keys():
            config = data_dict[dataset_name].copy()
            config["sampling_rate"] = sampling_rate
            config_list.append(config)
        else:
            raise ValueError(f"do not find {dataset_name}")
    return config_list


if __name__ == "__main__":
    dataset_names = ["cambrian_737k"]
    configs = data_list(dataset_names)
    for config in configs:
        print(config)
