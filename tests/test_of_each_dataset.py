import argparse
import unittest
import polars as pl


def compute_labels(df):
    return df.select((pl.col("label") == 1).sum()).item(), df.select((pl.col("label") == 0).sum()).item(), df.shape[0]

def compute_labels_text(df):
    return df.select((pl.col("label") == "bonafide").sum()).item(), df.select((pl.col("label") == "spoof").sum()).item(), df.shape[0]

def compute_labels_text_v2(df):
    return df.select((pl.col("label") == "real").sum()).item(), df.select((pl.col("label") == "fake").sum()).item(), df.shape[0]


def return_labels(df, name):
    return df.filter(pl.col("audio_path").str.contains(name, literal=True))['label'].item()


class MetaDataTest(unittest.TestCase):
    PATH = None
    ADD2022_track1_adoption_path = "add22adoption_track1.csv"
    ADD2022_track3_adoption_path = "add22adoption_track3.csv"
    ADD2022_track32R1_eval = "test/ADD2022_track3_r1.csv"
    ADD2022_track32R2_eval = "test/ADD2022_track3_r2.csv"
    ADD2022_track1_eval = "test/ADD2022_track1.csv"
    ADD2022_train = "add2022_train.csv"
    ADD2022_dev = "add2022_dev.csv"
    ADD2023_track12R1_eval = "test/ADD23_track12_r1.csv"
    ADD2023_track12R2_eval = "test/ADD23_track12_r2.csv"
    ADD2023_track12_train = "add23_track12_train.csv"
    ADD2023_track12_dev = "dev/add23_track12_dev.csv"
    arabic_audio_deepfakes = "arabicvoice_train.csv"
    ASVspoof2019_train = "asvspoof2019_train.csv"
    ASVspoof2019_dev = "dev/asvspoof2019_dev.csv"
    ASVspoof2019_test = "test/ASVspoof2019.csv"
    ASVspoof2021_df = "dev/asvspoof2021DF.csv"
    ASVspoof2021_la = "dev/asvspoof2021LA.csv"
    ASVspoof5_train = "asvspoof5_train.csv"
    ASVspoof5_dev = "dev/asvspoof5_dev.csv"
    ASVspoof5_test = "test/ASVspoof5.csv"
    CD_ADD_train = "cdadd_train.csv"
    CD_ADD_dev = "cdadd_dev.csv"
    CD_ADD_test = ""
    CD_ADD_TED = "test/CDADD.csv"
    CFAD = "cfad_train.csv"
    CodecFake_train = "CodecFace_train.csv"
    CVoiceFake = "cvoicefake.csv"
    DatasetSpoofMultilingualNDA_train = "nda_train.csv"
    DECRO = "decro_train.csv"
    DeepVoice = "deepvoice_train.csv"
    DeepFakeEval = "deepfake_eval_2024_train.csv"
    DFAAD_train = "DFAAD_train.csv"
    DFAAD_test = "test/DFAAD.csv"
    DDSD = "ddsd_train.csv"
    DiffSSD = "diffssd_train.csv"
    Elabs1 = "bluebomber_train.csv"
    Elabs2 = "sidneygercom_elevenlabsgrave002_train.csv"
    Elabs3 = "skypro1111_elevenlabs_dataset_train.csv"
    Elabs4_10 = "velocity_engg_eleven_train.csv"
    Elabs11 = "wpythonw_elevenlabs_multilinugal_v2_technoical_speech_train.csv"
    Elabs12 = "wpythonw_elevenlabs_cut_audios_train.csv"
    Elabs13_1 = "wpythonw_elevenlabs-0.9_train1.csv"
    Elabs13_2 = "wpythonw_elevenlabs-0.9_train2.csv"
    Elabs14 = "sh1man_elevenlabs_train.csv"
    Elabs_ours = "test/elevenlabs_ours.csv"
    Emofake_train = "emofake_train.csv"
    Emofake_dev = "dev/emofake_dev.csv"
    Emofake_test = "test/emofake.csv"
    EmoSpoof = "emospoof_train.csv"
    FakeOrReal_train = "for_train.csv"
    FMFCC = "fmcc_train.csv"
    GeminiFlash = "gemini-flash-2-0-speech_train.csv"
    InTheWild = "test/itw.csv"
    HyperkineticDisarthriaSpeech = "test/hds.csv"
    JSpaw = "j-spaw_train.csv"
    LatinaVoice = "latinavoice.csv"
    LibriVoc_train = "librivoc_train.csv"
    LibriVoc_dev = "dev/LibriVoc.csv"
    LibriVoc_test = "test/LibriVoc.csv"
    Masri = "masri_synthetic_train.csv"
    MAILABS = "m_ailabs.csv"
    MLAAD = "mlaad.csv"
    ODSS = "odss.csv"
    OpenSTT = "test/openstt_plus_plus.csv"
    PyAra = "pyara.csv"
    Samromour = "samromur_synthetic_train.csv"
    ShiftySpeech = "shiftyspeech_train.csv"
    SONAR = "test/sonar.csv"
    Speech2Latex = "speech2latex_train.csv"
    SpeechFake = "speechfake_train.csv"
    Spmis = "spmis_train.csv"
    SpoofCeleb = "spoofceleb_train.csv"
    SyntheticDisarthria = "test/syntetic_dysathria.csv" # not use
    Timit = "timit.csv"
    ToneSpeak_train = "tonespeak_train.csv"
    ToneSpeak_dev = "tonespeak_dev.csv"
    VoiceWukong = "test/wukong.csv"
    VoxCeleb2 = "voxceleb2_train.csv"
    VoxCelebSpoof = "voxcelebspoof_train.csv"
    WavFake = "wavfake_train.csv"
    XMAD = "xmad_train.csv"


    # def test_ADD2022_track1_adoption(self):
    #     df_path = self.PATH + self.ADD2022_track1_adoption_path
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 300)
    #     self.assertEqual(spoofes, 700)
    #     self.assertEqual(total, 1000)
    #     self.assertEqual(return_labels(df, "ADD_A_00000000.wav"), 0)
    #     self.assertEqual(return_labels(df, "ADD_A_00000003.wav"), 0)
    #     self.assertEqual(return_labels(df, "ADD_A_00000009.wav"), 0)
    #     self.assertEqual(return_labels(df, "ADD_A_00000971.wav"), 1)
    #     self.assertEqual(return_labels(df, "ADD_A_00000984.wav"), 1)
    #     self.assertEqual(return_labels(df, "ADD_A_00000991.wav"), 1)

    # def test_ADD2022_track3_adoption(self):
    #     df_path = self.PATH + self.ADD2022_track3_adoption_path
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 0)
    #     self.assertEqual(spoofes, 893)
    #     self.assertEqual(total, 893)
    #     self.assertEqual(return_labels(df, "ADD_A_00000329.wav"), 0)
    #     self.assertEqual(return_labels(df, "ADD_A_00000706.wav"), 0)
    #     self.assertEqual(return_labels(df, "ADD_A_00000709.wav"), 0)

    # def test_ADD2022_track32R1_eval(self):
    #     df_path = self.PATH + self.ADD2022_track32R1_eval
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 20776)
    #     self.assertEqual(spoofes, 92085)
    #     self.assertEqual(total, 112861)
    #     self.assertEqual(return_labels(df, "ADD_E3_00000002.wav"), 0)
    #     self.assertEqual(return_labels(df, "ADD_E3_00000009.wav"), 0)
    #     self.assertEqual(return_labels(df, "ADD_E3_00000003.wav"), 1)
    #     self.assertEqual(return_labels(df, "ADD_E3_00000005.wav"), 1)

    # def test_ADD2022_track32R2_eval(self):
    #     df_path = self.PATH + self.ADD2022_track32R2_eval
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 20776)
    #     self.assertEqual(spoofes, 106085)
    #     self.assertEqual(total, 126861)
    #     self.assertEqual(return_labels(df, "ADD_E3_00000000.wav"), 0)
    #     self.assertEqual(return_labels(df, "ADD_E3_00000004.wav"), 0)
    #     self.assertEqual(return_labels(df, "ADD_E3_00000005.wav"), 1)
    #     self.assertEqual(return_labels(df, "ADD_E3_00000002.wav"), 1)

    # def test_ADD2022_track1_eval(self):
    #     df_path = self.PATH + self.ADD2022_track1_eval
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 31334)
    #     self.assertEqual(spoofes, 77865)
    #     self.assertEqual(total, 109199)
    #     self.assertEqual(return_labels(df, "ADD_E1_00000000.wav"), 0)
    #     self.assertEqual(return_labels(df, "ADD_E1_00000007.wav"), 0)
    #     self.assertEqual(return_labels(df, "ADD_E1_00000001.wav"), 1)
    #     self.assertEqual(return_labels(df, "ADD_E1_00000009.wav"), 1)

    # def test_ADD2022_train(self):
    #     df_path = self.PATH + self.ADD2022_train
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 3012)
    #     self.assertEqual(spoofes, 24072)
    #     self.assertEqual(total, 27084)
    #     self.assertEqual(return_labels(df, "ADD_T_00003012.wav"), 0)
    #     self.assertEqual(return_labels(df, "ADD_T_00003018.wav"), 0)
    #     self.assertEqual(return_labels(df, "ADD_T_00000000.wav"), 1)
    #     self.assertEqual(return_labels(df, "ADD_T_00000008.wav"), 1)

    # def test_ADD2022_dev(self):
    #     df_path = self.PATH + self.ADD2022_dev
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 2307)
    #     self.assertEqual(spoofes, 26017)
    #     self.assertEqual(total, 28324)
    #     self.assertEqual(return_labels(df, "ADD_D_00002307.wav"), 0)
    #     self.assertEqual(return_labels(df, "ADD_D_00002312.wav"), 0)
    #     self.assertEqual(return_labels(df, "ADD_D_00000000.wav"), 1)
    #     self.assertEqual(return_labels(df, "ADD_D_00000008.wav"), 1)

    # def test_ADD2023_track12R1_eval(self):
    #     df_path = self.PATH + self.ADD2023_track12R1_eval
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 80000)
    #     self.assertEqual(spoofes, 31976)
    #     self.assertEqual(total, 111976)
    #     self.assertEqual(return_labels(df, "ADD2023_T1.2R1_E_00000000.wav"), 0)
    #     self.assertEqual(return_labels(df, "ADD2023_T1.2R1_E_00000006.wav"), 0)
    #     self.assertEqual(return_labels(df, "ADD2023_T1.2R1_E_00000001.wav"), 1)
    #     self.assertEqual(return_labels(df, "ADD2023_T1.2R1_E_00000009.wav"), 1)

    # def test_ADD2023_track12R2_eval(self):
    #     df_path = self.PATH + self.ADD2023_track12R2_eval
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 87500)
    #     self.assertEqual(spoofes, 30977)
    #     self.assertEqual(total, 118477)
    #     self.assertEqual(return_labels(df, "ADD2023_T1.2R2_E_00000004.wav"), 0)
    #     self.assertEqual(return_labels(df, "ADD2023_T1.2R2_E_00000007.wav"), 0)
    #     self.assertEqual(return_labels(df, "ADD2023_T1.2R2_E_00000000.wav"), 1)
    #     self.assertEqual(return_labels(df, "ADD2023_T1.2R2_E_00000008.wav"), 1)

    # def test_ADD2023_track12_train(self):
    #     df_path = self.PATH + self.ADD2023_track12_train
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 3012)
    #     self.assertEqual(spoofes, 24072)
    #     self.assertEqual(total, 27084)
    #     self.assertEqual(return_labels(df, "ADD2023_T1.2_T_00000000.wav"), 0)
    #     self.assertEqual(return_labels(df, "ADD2023_T1.2_T_00000010.wav"), 0)
    #     self.assertEqual(return_labels(df, "ADD2023_T1.2_T_00000005.wav"), 1)
    #     self.assertEqual(return_labels(df, "ADD2023_T1.2_T_00000063.wav"), 1)

    # def test_ADD2023_track12_dev(self):
    #     df_path = self.PATH + self.ADD2023_track12_dev
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 2307)
    #     self.assertEqual(spoofes, 26017)
    #     self.assertEqual(total, 28324)
    #     self.assertEqual(return_labels(df, "ADD2023_T1.2_D_00000000.wav"), 0)
    #     self.assertEqual(return_labels(df, "ADD2023_T1.2_D_00000010.wav"), 0)
    #     self.assertEqual(return_labels(df, "ADD2023_T1.2_D_00000001.wav"), 1)
    #     self.assertEqual(return_labels(df, "ADD2023_T1.2_D_00000142.wav"), 1)

    # def test_arabic_audio_deepfakes(self):
    #     df_path = self.PATH + self.arabic_audio_deepfakes
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 2570)
    #     self.assertEqual(spoofes, 16991)
    #     self.assertEqual(total, 19561)
    #     self.assertEqual(return_labels(df, "/0.wav"), 0)
    #     self.assertEqual(return_labels(df, "/1.wav"), 0)
    #     self.assertEqual(return_labels(df, "/3.wav"), 1)
    #     self.assertEqual(return_labels(df, "/14.wav"), 1)

    # def test_ASVspoof2019_train(self):
    #     df_path = self.PATH + self.ASVspoof2019_train
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels_text(df)
    #     self.assertEqual(bonafides, 2580)
    #     self.assertEqual(spoofes, 22800)
    #     self.assertEqual(total, 25380)
    #     self.assertEqual(return_labels(df, "LA_T_1056709"), "spoof")
    #     self.assertEqual(return_labels(df, "LA_T_1647444"), "spoof")
    #     self.assertEqual(return_labels(df, "LA_T_1138215"), "bonafide")
    #     self.assertEqual(return_labels(df, "LA_T_1699801"), "bonafide")

    # def test_ASVspoof2019_dev(self):
    #     df_path = self.PATH + self.ASVspoof2019_dev
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels_text(df)
    #     self.assertEqual(bonafides, 2548)
    #     self.assertEqual(spoofes, 22296)
    #     self.assertEqual(total, 24844)
    #     self.assertEqual(return_labels(df, "LA_D_1008730"), "spoof")
    #     self.assertEqual(return_labels(df, "LA_D_9967770"), "spoof")
    #     self.assertEqual(return_labels(df, "LA_D_1105538"), "bonafide")
    #     self.assertEqual(return_labels(df, "LA_D_9841868"), "bonafide")

    # def test_ASVspoof2019_test(self):
    #     df_path = self.PATH + self.ASVspoof2019_test
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels_text(df)
    #     self.assertEqual(bonafides, 7355)
    #     self.assertEqual(spoofes, 63882)
    #     self.assertEqual(total, 71237)
    #     self.assertEqual(return_labels(df, "LA_E_2834763"), "spoof")
    #     self.assertEqual(return_labels(df, "LA_E_8877452"), "spoof")
    #     self.assertEqual(return_labels(df, "LA_E_5849185"), "bonafide")
    #     self.assertEqual(return_labels(df, "LA_E_4581379"), "bonafide")

    # def test_ASVspoof2021_df(self):
    #     df_path = self.PATH + self.ASVspoof2021_df
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels_text(df)
    #     self.assertEqual(bonafides, 22617)
    #     self.assertEqual(spoofes, 589212)
    #     self.assertEqual(total, 611829)
    #     self.assertEqual(return_labels(df, "DF_E_2000011"), "spoof")
    #     self.assertEqual(return_labels(df, "DF_E_4999993"), "spoof")
    #     self.assertEqual(return_labels(df, "DF_E_2000053"), "bonafide")
    #     self.assertEqual(return_labels(df, "DF_E_4999880"), "bonafide")

    # def test_ASVspoof2021_la(self):
    #     df_path = self.PATH + self.ASVspoof2021_la
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels_text(df)
    #     self.assertEqual(bonafides, 18452)
    #     self.assertEqual(spoofes, 163114)
    #     self.assertEqual(total, 181566)
    #     self.assertEqual(return_labels(df, "LA_E_5464494"), "spoof")
    #     self.assertEqual(return_labels(df, "LA_E_1465357"), "spoof")
    #     self.assertEqual(return_labels(df, "LA_E_9847998"), "bonafide")
    #     self.assertEqual(return_labels(df, "LA_E_2369469"), "bonafide")

    # def test_ASVspoof5_train(self):
    #     df_path = self.PATH + self.ASVspoof5_train
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels_text(df)
    #     self.assertEqual(bonafides, 18797)
    #     self.assertEqual(spoofes, 163560)
    #     self.assertEqual(total, 182357)
    #     self.assertEqual(return_labels(df, "T_0000000008"), "spoof")
    #     self.assertEqual(return_labels(df, "T_0000182356"), "spoof")
    #     self.assertEqual(return_labels(df, "T_0000000019"), "bonafide")
    #     self.assertEqual(return_labels(df, "T_0000182310"), "bonafide")

    # def test_ASVspoof5_dev(self):
    #     df_path = self.PATH + self.ASVspoof5_dev
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels_text(df)
    #     self.assertEqual(bonafides, 31334)
    #     self.assertEqual(spoofes, 109616)
    #     self.assertEqual(total, 140950)
    #     self.assertEqual(return_labels(df, "D_0000000001"), "spoof")
    #     self.assertEqual(return_labels(df, "D_0002959867"), "spoof")
    #     self.assertEqual(return_labels(df, "D_0000000631"), "bonafide")
    #     self.assertEqual(return_labels(df, "D_0002959909"), "bonafide")

    # def test_ASVspoof5_test(self):
    #     df_path = self.PATH + self.ASVspoof5_test
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels_text(df)
    #     self.assertEqual(bonafides, 138688)
    #     self.assertEqual(spoofes, 542086)
    #     self.assertEqual(total, 680774)
    #     self.assertEqual(return_labels(df, "E_0009538969"), "spoof")
    #     self.assertEqual(return_labels(df, "E_0009249178"), "spoof")
    #     self.assertEqual(return_labels(df, "E_0004993854"), "bonafide")
    #     self.assertEqual(return_labels(df, "E_0006028981"), "bonafide")

    # def test_CD_ADD_train(self):
    #     df_path = self.PATH + self.CD_ADD_train
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 18339)
    #     self.assertEqual(spoofes, 88224)
    #     self.assertEqual(total, 106563)
    #     self.assertEqual(return_labels(df, "/103/1241/103_1241_000004_000002/real.wav"), 1)
    #     self.assertEqual(return_labels(df, "/103/1241/103_1241_000045_000001/real.wav"), 1)
    #     self.assertEqual(return_labels(df, "/103/1241/103_1241_000004_000002/openvoice.wav"), 0)
    #     self.assertEqual(return_labels(df, "/103/1241/103_1241_000014_000003/yourTTS.wav"), 0)

    # def test_CD_ADD_dev(self):
    #     df_path = self.PATH + self.CD_ADD_dev
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 3111)
    #     self.assertEqual(spoofes, 18221-3111)
    #     self.assertEqual(total, 18221)
    #     self.assertEqual(return_labels(df, "/1272/128104/1272_128104_000003_000000/real.wav"), 1)
    #     self.assertEqual(return_labels(df, "/1272/128104/1272_128104_000003_000001/real.wav"), 1)
    #     self.assertEqual(return_labels(df, "/1272/128104/1272_128104_000003_000000/openvoice.wav"), 0)
    #     self.assertEqual(return_labels(df, "/1272/128104/1272_128104_000003_000001/seamless.wav"), 0)

    # def test_CD_ADD_TED(self):
    #     df_path = self.PATH + self.CD_ADD_TED
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 2762 + 899)
    #     self.assertEqual(spoofes, 16006-2762 + 4780-899)
    #     self.assertEqual(total, 16006 + 4780)
    #     self.assertEqual(return_labels(df, "/1089/134686/1089_134686_000001_000001/openvoice.wav"), 0)
    #     self.assertEqual(return_labels(df, "/AimeeMullins_2009P/AimeeMullins_2009P_1/openvoice.wav"), 0)
    #     self.assertEqual(return_labels(df, "/1089/134686/1089_134686_000001_000001/real.wav"), 1)
    #     self.assertEqual(return_labels(df, "/AimeeMullins_2009P/AimeeMullins_2009P_1/real.wav"), 1)

    # def test_CFAD(self):
    #     df_path = self.PATH + self.CFAD
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 115896)
    #     self.assertEqual(spoofes, 231600)
    #     self.assertEqual(total, 347496)
    #     self.assertEqual(return_labels(df, "/clean_version/dev_clean/fake_clean/gl/SSB03540001_gl.wav"), 0)
    #     self.assertEqual(return_labels(df, "/noisy_version/train_noise/fake_noise/wavenet/SSB06860073_wavenet_n18_snr0.wav"), 0)
    #     self.assertEqual(return_labels(df, "/clean_version/dev_clean/real_clean/aishell1/BAC009S0724W0145.wav"), 1)
    #     self.assertEqual(return_labels(df, "/noisy_version/train_noise/real_noise/thchs30/A7_183_n77_snr5.wav"), 1)


    # def test_CodecFake_train(self):
    #     df_path = self.PATH + self.CodecFake_train
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 220547)
    #     self.assertEqual(spoofes, 1205196 - 220547)
    #     self.assertEqual(total, 1205196)
    #     self.assertEqual(return_labels(df, "train/F01_SSB13650058.wav"), 0)
    #     self.assertEqual(return_labels(df, "train/F03_SSB13280206.wav"), 0)
    #     self.assertEqual(return_labels(df, "train/SSB13650058.wav"), 1)
    #     self.assertEqual(return_labels(df, "train/SSB04700104.wav"), 1)

    # def test_CVoiceFake(self):
    #     df_path = self.PATH + self.CVoiceFake
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 23544)
    #     self.assertEqual(spoofes, 114592)
    #     self.assertEqual(total, 138136)
    #     self.assertEqual(return_labels(df, "/de/griffin_lim_generated/common_voice_de_38027983_Gen.mp3"), 0)
    #     self.assertEqual(return_labels(df, "/de/griffin_lim_generated/common_voice_de_38024996_Gen.mp3"), 0)
    #     self.assertEqual(return_labels(df, "de/Bonafide/common_voice_de_38027994.mp3"), 1)
    #     self.assertEqual(return_labels(df, "/de/Bonafide/common_voice_de_38024998.mp3"), 1)

    # def test_DatasetSpoofMultilingualNDA_train(self):
    #     df_path = self.PATH + self.DatasetSpoofMultilingualNDA_train
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 77824)
    #     self.assertEqual(spoofes, 106495)
    #     self.assertEqual(total, 184319)
    #     self.assertEqual(return_labels(df, "/your_tts/eng2_male-en-2_7803_.wav"), 0)
    #     self.assertEqual(return_labels(df, "/fast_pitch/eng2_VCTK_p268_26060_.wav"), 0)
    #     self.assertEqual(return_labels(df, "/YOU0000017299_0.wav"), 1)
    #     self.assertEqual(return_labels(df, "/WIDE_SPEECH_channel_0_02_valid_WR034241_0.wav"), 1)


    # def test_DECRO(self):
    #     df_path = self.PATH + self.DECRO
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     # print(compute_labels(df))
    #     self.assertEqual(bonafides, 6109 + 6109 + 9000 + 3049 + 4306 + 5128)
    #     self.assertEqual(spoofes, 12015 + 12015 + 17850 + 10503 + 14884 + 17413)
    #     self.assertEqual(total, 118381)
    #     self.assertEqual(return_labels(df, "20032115"), 0)
    #     self.assertEqual(return_labels(df, "20033611"), 0)
    #     self.assertEqual(return_labels(df, "T0055G0034S0353"), 1)
    #     self.assertEqual(return_labels(df, "T0055G0013S0223"), 1)

    # def test_DeepVoice(self):
    #     df_path = self.PATH + self.DeepVoice
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 628)
    #     self.assertEqual(spoofes, 4425)
    #     self.assertEqual(total, 4425 + 628)
    #     self.assertEqual(return_labels(df, "Obama-to-Biden_frag0.wav"), 0)
    #     self.assertEqual(return_labels(df, "trump-to-taylor_frag9.wav"), 0)
    #     self.assertEqual(return_labels(df, "biden-original_frag46.wav"), 1)
    #     self.assertEqual(return_labels(df, "taylor-original_frag43.wav"), 1)

    # def test_DeepFakeEval(self):
    #     df_path = self.PATH + self.DeepFakeEval
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 1167)
    #     self.assertEqual(spoofes, 813)
    #     self.assertEqual(total, 1980)
    #     self.assertEqual(return_labels(df, "AYzYzT6ZyOyIXAKjzXNJfNugu8.mp3"), 0)
    #     self.assertEqual(return_labels(df, "-3yrABevXoXoMUCu3VsqL4r6FRk."), 0)
    #     self.assertEqual(return_labels(df, "3Ojtwbxwqcg3HSY6Z7sO3WlczI.mp3"), 1)
    #     self.assertEqual(return_labels(df, "Jsgim-30QZECKyBUSQ833b5t88.mp3"), 1)

    # def test_DFAAD_train(self):
    #     df_path = self.PATH + self.DFAAD_train
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 43700)
    #     self.assertEqual(spoofes, 204200-43700)
    #     self.assertEqual(total, 204200)
    #     self.assertEqual(return_labels(df, "p347_140_GradTTS.flac"), 0)
    #     self.assertEqual(return_labels(df, "p282_277_matcha.wav"), 0)
    #     self.assertEqual(return_labels(df, "train/p275_201.wav"), 1)
    #     self.assertEqual(return_labels(df, "train/p334_299.wav"), 1)

    # def test_DFAAD_test(self):
    #     df_path = self.PATH + self.DFAAD_test
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 755)
    #     self.assertEqual(spoofes, 1800+1955 - 755)
    #     self.assertEqual(total, 1800+1955)

    # def test_DDSD(self):
    #     df_path = self.PATH + self.DDSD
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 0)
    #     self.assertEqual(spoofes, 183400)
    #     self.assertEqual(total, 183400)

    # def test_DiffSSD(self):
    #     df_path = self.PATH + self.DiffSSD
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 0)
    #     self.assertEqual(spoofes, 70000)
    #     self.assertEqual(total, 70000)    

    # def test_ELabs1(self):
    #     df_path = self.PATH + self.Elabs1
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 0)
    #     self.assertEqual(spoofes, 11)
    #     self.assertEqual(total, 11) 

    # def test_ELabs2(self):
    #     df_path = self.PATH + self.Elabs2
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 0)
    #     self.assertEqual(spoofes, 47)
    #     self.assertEqual(total, 47)

    # def test_ELabs3(self):
    #     df_path = self.PATH + self.Elabs3
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 0)
    #     self.assertEqual(spoofes, 1388)
    #     self.assertEqual(total, 1388)

    # def test_ELabs4_10(self):
    #     df_path = self.PATH + self.Elabs4_10
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 0)
    #     self.assertEqual(spoofes, 1000 + 200 + 200 + 200 + 200 + 1000)
    #     self.assertEqual(total, 2800)

    # def test_ELabs11(self):
    #     df_path = self.PATH + self.Elabs11
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels_text_v2(df)
    #     self.assertEqual(bonafides, 0)
    #     self.assertEqual(spoofes, 24)
    #     self.assertEqual(total, 24)

    # def test_Elabs12(self):
    #     df_path = self.PATH + self.Elabs12
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels_text_v2(df)
    #     self.assertEqual(bonafides, 0)
    #     self.assertEqual(spoofes, 182)
    #     self.assertEqual(total, 182)
    

    # def test_Elabs13(self):
    #     df_path = self.PATH + self.Elabs13_1
    #     df = pl.read_csv(df_path)
    #     bonafides1, spoofes1, total1 = compute_labels_text_v2(df)
    #     df_path = self.PATH + self.Elabs13_2
    #     df = pl.read_csv(df_path)
    #     bonafides2, spoofes2, total2 = compute_labels_text_v2(df)
    #     bonafides = bonafides1 + bonafides2
    #     spoofes = spoofes1 + spoofes2
    #     total = total1 + total2
    #     self.assertEqual(bonafides, 1347)
    #     self.assertEqual(spoofes, 524)
    #     self.assertEqual(total, 1347 + 524)

    # def test_Elabs14(self):
    #     df_path = self.PATH + self.Elabs14
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 0)
    #     self.assertEqual(spoofes, 4266)
    #     self.assertEqual(total, 4266)

    # def test_ElabsOurs(self):
    #     df_path = self.PATH + self.Elabs_ours
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 0)
    #     self.assertEqual(spoofes, 309)
    #     self.assertEqual(total, 309)

    
    # def test_Emofake_train(self):
    #     df_path = self.PATH + self.Emofake_train
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 10500)
    #     self.assertEqual(spoofes, 16800)
    #     self.assertEqual(total, 27300)
    #     self.assertEqual(return_labels(df, "S2_Neutral2Sad_0011_000141.wav"), 0)
    #     self.assertEqual(return_labels(df, "S1_Neutral2Surprise_0011_000336.wav"), 0)
    #     self.assertEqual(return_labels(df, "0016_Angry_000636.wav"), 1)
    #     self.assertEqual(return_labels(df, "0016_Surprise_001576.wav"), 1)

    # def test_Emofake_dev(self):
    #     df_path = self.PATH + self.Emofake_dev
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 3500)
    #     self.assertEqual(spoofes, 5600)
    #     self.assertEqual(total, 9100)
    #     self.assertEqual(return_labels(df, "S1_Surprise2Happy_0019_001682.wav"), 0)
    #     self.assertEqual(return_labels(df, "S1_Surprise2Angry_0019_001478.wav"), 0)
    #     self.assertEqual(return_labels(df, "0020_Sad_001105.wav"), 1)
    #     self.assertEqual(return_labels(df, "0020_Angry_000633.wav"), 1)

    # def test_Emofake_test(self):
    #     df_path = self.PATH + self.Emofake_test
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 3500)
    #     self.assertEqual(spoofes, 14000)
    #     self.assertEqual(total, 17500)
    #     self.assertEqual(return_labels(df, "0018_Surprise_001539.wav"), 1)
    #     self.assertEqual(return_labels(df, "0014_Surprise_001650.wav"), 1)
    #     self.assertEqual(return_labels(df, "S4_Sad2Happy_0018_001345.wav"), 0)
    #     self.assertEqual(return_labels(df, "S6_Sad2Angry_0018_001285.wav"), 0)

    # def test_EmoSpoof(self):
    #     df_path = self.PATH + self.EmoSpoof
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 0)
    #     self.assertEqual(spoofes, 12000 + 12000 + 12000)
    #     self.assertEqual(total, 36000)

    # def test_FakeOrReal_train(self):
    #     df_path = self.PATH + self.FakeOrReal_train
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 34605)
    #     self.assertEqual(spoofes, 34711)
    #     self.assertEqual(total, 69316)
    #     self.assertEqual(return_labels(df, "training/fake/file23094.mp3"), 0)
    #     self.assertEqual(return_labels(df, "training/fake/file27456.mp3"), 0)
    #     self.assertEqual(return_labels(df, "training/real/file1.wav"), 1)
    #     self.assertEqual(return_labels(df, "training/real/file10006.wav"), 1)

    # def test_FMFCC(self):
    #     df_path = self.PATH + self.FMFCC
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 10000)
    #     self.assertEqual(spoofes, 40000)
    #     self.assertEqual(total, 50000)
    #     self.assertEqual(return_labels(df, "20049821.wav"), 0)
    #     self.assertEqual(return_labels(df, "20049961.wav"), 0)
    #     self.assertEqual(return_labels(df, "20049995.wav"), 1)
    #     self.assertEqual(return_labels(df, "20050000.wav"), 1)

    # def test_GeminiFlash(self):
    #     df_path = self.PATH + self.GeminiFlash
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 0)
    #     self.assertEqual(spoofes, 47575)
    #     self.assertEqual(total, 47575)

    # def test_InTheWild(self):
    #     df_path = self.PATH + self.InTheWild
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 19963)
    #     self.assertEqual(spoofes, 11816)
    #     self.assertEqual(total, 31779)
    #     self.assertEqual(return_labels(df, "/4.wav"), 1)
    #     self.assertEqual(return_labels(df, "/7.wav"), 1)
    #     self.assertEqual(return_labels(df, "/0.wav"), 0)
    #     self.assertEqual(return_labels(df, "/1.wav"), 0)

    # def test_HyperkineticDisarthriaSpeech(self):
    #         df_path = self.PATH + self.HyperkineticDisarthriaSpeech
    #         df = pl.read_csv(df_path)
    #         bonafides, spoofes, total = compute_labels(df)
    #         self.assertEqual(bonafides, 4000)
    #         self.assertEqual(spoofes, 0)
    #         self.assertEqual(total, 4000)

    # def test_JSpaw(self):
    #     df_path = self.PATH + self.JSpaw
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 800 + 24000)
    #     self.assertEqual(spoofes, 1600)
    #     self.assertEqual(total, 2400 + 24000)
    #     self.assertEqual(return_labels(df, "F001_R1_E2_L1_BU"), 0)
    #     self.assertEqual(return_labels(df, "F001_R1_E3_L1_BX"), 0)
    #     self.assertEqual(return_labels(df, "F001_R1_E2_M2_BT"), 1)
    #     self.assertEqual(return_labels(df, "F001_R1_E3_M2_BX"), 1)

    # def test_LatinaVoice(self):
    #     df_path = self.PATH + self.LatinaVoice
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 22816)
    #     self.assertEqual(spoofes, 16000 * 3 + 5000 * 2)
    #     self.assertEqual(total, 16000 * 3 + 10000 + 22816)
    #     self.assertEqual(return_labels(df, "CycleGAN-arf_00295_00101634363-arf_02121_002402.wav"), 0)
    #     self.assertEqual(return_labels(df, "Diff-arf_00610_00152495772-arf_03034_0178211575.wav"), 0)
    #     self.assertEqual(return_labels(df, "arf_00295_00000740990.wav"), 1)
    #     self.assertEqual(return_labels(df, "arf_00295_00131212768.wav"), 1)
    
    # def test_LibriVoc_train(self):
    #     df_path = self.PATH + self.LibriVoc_train
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 7920)
    #     self.assertEqual(spoofes, 7920 * 6)
    #     self.assertEqual(total, 7920 * 7)
    #     self.assertEqual(return_labels(df, "wavegrad/5322_7679_000021_000002_gen.wav"), 0)
    #     self.assertEqual(return_labels(df, "diffwave/4640_19188_000021_000025_gen.wav"), 0)
    #     self.assertEqual(return_labels(df, "gt/27_123349_000006_000000.wav"), 1)
    #     self.assertEqual(return_labels(df, "gt/5322_7679_000021_000002.wav"), 1)

    # def test_LibriVoc_dev(self):
    #     df_path = self.PATH + self.LibriVoc_dev
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 2640)
    #     self.assertEqual(spoofes, 2640 * 6)
    #     self.assertEqual(total, 2640 * 7)
    #     self.assertEqual(return_labels(df, "wavegrad/5339_14134_000064_000000_gen.wav"), 0)
    #     self.assertEqual(return_labels(df, "diffwave/8312_279791_000038_000007_gen.wav"), 0)
    #     self.assertEqual(return_labels(df, "gt/5339_14134_000064_000000.wav"), 1)
    #     self.assertEqual(return_labels(df, "gt/8312_279791_000038_000007.wav"), 1)

    # def test_LibriVoc_test(self):
    #     df_path = self.PATH + self.LibriVoc_test
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 2641)
    #     self.assertEqual(spoofes, 2641 * 6)
    #     self.assertEqual(total, 2641 * 7)
    #     self.assertEqual(return_labels(df, "wavegrad/6147_34605_000006_000009_gen.wav"), 0)
    #     self.assertEqual(return_labels(df, "diffwave/4830_25898_000023_000001_gen.wav"), 0)
    #     self.assertEqual(return_labels(df, "gt/6147_34605_000006_000009.wav"), 1)
    #     self.assertEqual(return_labels(df, "gt/4830_25898_000023_000001.wav"), 1)

    # def test_Masri(self):
    #     df_path = self.PATH + self.Masri
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 0)
    #     self.assertEqual(spoofes, 52500)
    #     self.assertEqual(total, 52500)

    # def test_MAILABS(self):
    #     df_path = self.PATH + self.MAILABS
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 493669)
    #     self.assertEqual(spoofes, 0)
    #     self.assertEqual(total, 493669)

    # def test_MLAAD(self):
    #     df_path = self.PATH + self.MLAAD
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 0)
    #     self.assertEqual(spoofes, 201000)
    #     self.assertEqual(total, 201000)
    
    # def test_ODSS(self):
    #     df_path = self.PATH + self.ODSS
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 7961)
    #     self.assertEqual(spoofes, 7961 + 11032)
    #     self.assertEqual(total, 7961 * 2 + 11032)
    #     self.assertEqual(return_labels(df, "hifigan/hifi-tts/11614/catholicmorals_55_stapleton_0012.wav"), 0)
    #     self.assertEqual(return_labels(df, "vits/hifi-tts/11614/catholicmorals_55_stapleton_0012.wav"), 0)
    #     self.assertEqual(return_labels(df, "natural/hifi-tts/11614/catholicmorals_55_stapleton_0012.wav"), 1)
    #     self.assertEqual(return_labels(df, "natural/hifi-tts/11614/barontrump_07_lockwood_0261.wav"), 1)

    # def test_OpenSTT(self):
    #     df_path = self.PATH + self.OpenSTT
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 61989)
    #     self.assertEqual(spoofes, 0)
    #     self.assertEqual(total, 61989)

    # def test_PyAra(self):
    #     df_path = self.PATH + self.PyAra
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 73583)
    #     self.assertEqual(spoofes, 128195)
    #     self.assertEqual(total, 73583 + 128195)
    #     self.assertEqual(return_labels(df, "alg_1_0.wav"), 0)
    #     self.assertEqual(return_labels(df, "alg_1_10004.wav"), 0)
    #     self.assertEqual(return_labels(df, "real_0.wav"), 1)
    #     self.assertEqual(return_labels(df, "real_10004.wav"), 1)

    # def test_Samromour(self):
    #     df_path = self.PATH + self.Samromour
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 0)
    #     self.assertEqual(spoofes, 62700)
    #     self.assertEqual(total, 62700)

    # def test_ShiftySpeech(self):
    #     df_path = self.PATH + self.ShiftySpeech
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 58806)
    #     self.assertEqual(spoofes, 255940 + 2109416)
    #     self.assertEqual(total, 255940 + 2109416 + 58806)
    #     self.assertEqual(return_labels(df, "Vocoders/apnet2/aishell_flac/BAC009S0905W0133.flac"), 0)
    #     self.assertEqual(return_labels(df, "TTS/VITS/VCTK/p256_189.flac"), 0)
    #     self.assertEqual(return_labels(df, "real-data/aishell/BAC009S0912W0337.wav"), 1)
    #     self.assertEqual(return_labels(df, "real-data/jsut/BASIC5000_2499.wav"), 1)

    # def test_sonar(self):
    #     df_path = self.PATH + self.SONAR
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 2274)
    #     self.assertEqual(spoofes, 3948 - 2274)
    #     self.assertEqual(total, 3948)
    #     self.assertEqual(return_labels(df, "/AudioGen/0.wav"), 0)
    #     self.assertEqual(return_labels(df, "/FlashSpeech/0.wav"), 0)
    #     self.assertEqual(return_labels(df, "real_samples/1580_141084_000050_000001.wav"), 1)
    #     self.assertEqual(return_labels(df, "real_samples/7127_75946_000043_000000.wav"), 1)

    # def test_Speech2Latex(self):
    #     df_path = self.PATH + self.Speech2Latex
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 43004 + 800 + 24634)
    #     self.assertEqual(spoofes, 188392)
    #     self.assertEqual(total, 188392 + 43004 + 800 + 24634)
    #     self.assertEqual(return_labels(df, "5350_1097.wav"), 1)
    #     self.assertEqual(return_labels(df, "456_4736.wav"), 1)
    #     self.assertEqual(return_labels(df, "audio_28_0.wav"), 0)
    #     self.assertEqual(return_labels(df, "audio_1401_3113.wav"), 0)

    # def test_SpeechFake(self):
    #     df_path = self.PATH + self.SpeechFake
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 288994)
    #     self.assertEqual(spoofes, 2514072 + 1286961)
    #     self.assertEqual(total, 288994 + 2514072 + 1286961)
    #     self.assertEqual(return_labels(df, "BD_new/BigVGAN/Aishell/BAC009S0017W0431.wav"), 0)
    #     self.assertEqual(return_labels(df, "MD_new/CosyVoice/ja/common_voice_ja_26081041.wav"), 0)
    #     self.assertEqual(return_labels(df, "Real/LibriTTS/train-clean-100/103/1241/103_1241_000000_000001.wav"), 1)
    #     self.assertEqual(return_labels(df, "Real/CommonVoice/en/train/en_train_0/common_voice_en_20088959.wav"), 1)

    # def test_Spmis(self):
    #     df_path = self.PATH + self.Spmis
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 0)
    #     self.assertEqual(spoofes, 1495437)
    #     self.assertEqual(total, 1495437)

    # def test_SpoofCeleb(self):
    #     df_path = self.PATH + self.SpoofCeleb
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 248164)
    #     self.assertEqual(spoofes, 2687293- 248164 - 1)
    #     self.assertEqual(total, 2687293- 1)
    #     self.assertEqual(return_labels(df, "a06/id10345/Br6vAoj_6gI-00009-002.flac"), 0)
    #     self.assertEqual(return_labels(df, "a01/id11170/_lp2R7hhyHM-00011-001.flac"), 0)
    #     self.assertEqual(return_labels(df, "a00/id10321/oinBZMkxgts-00008-002.flac"), 1)
    #     self.assertEqual(return_labels(df, "a00/id10318/YYsxcZ5saac-00002-006.flac"), 1)

    # def test_synthetic_disrthria(self):
    #     df_path = self.PATH + self.SyntheticDisarthria
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 0)
    #     self.assertEqual(spoofes, 2976)
    #     self.assertEqual(total, 2976)

    # def test_Timit(self):
    #     df_path = self.PATH + self.Timit
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 0)
    #     self.assertEqual(spoofes, 79120)
    #     self.assertEqual(total, 79120)

    # def test_ToneSpeak_train(self):
    #     df_path = self.PATH + self.ToneSpeak_train
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 0)
    #     self.assertEqual(spoofes, 6298)
    #     self.assertEqual(total, 6298)

    # def test_ToneSpeak_dev(self):
    #     df_path = self.PATH + self.ToneSpeak_dev
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 0)
    #     self.assertEqual(spoofes, 700)
    #     self.assertEqual(total, 700)

    def test_VoiceWukong(self):
        df_path = self.PATH + self.VoiceWukong
        df = pl.read_csv(df_path)
        bonafides, spoofes, total = compute_labels(df)
        self.assertEqual(bonafides, 413400)
        self.assertEqual(spoofes, 413400)
        self.assertEqual(total, 826800)
        self.assertEqual(return_labels(df, "NoiseAdded-animal20/zh/audio7201.wav"), 0)
        self.assertEqual(return_labels(df, "Alldataset32K/en/audio7601.wav"), 0)
        self.assertEqual(return_labels(df, "/Alldataset/zh/audio1.wav"), 1)
        self.assertEqual(return_labels(df, "Dataset/Alldataset/zh/audio2.wav"), 1)

    # def test_VoxCeleb2(self):
    #     df_path = self.PATH + self.VoxCeleb2
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 1092009)
    #     self.assertEqual(spoofes, 0)
    #     self.assertEqual(total, 1092009)

    # def test_VoxCelebSpoof(self):
    #     df_path = self.PATH + self.VoxCelebSpoof
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 0)
    #     self.assertEqual(spoofes, 12510 + 190040)
    #     self.assertEqual(total, 190040 + 12510)

    # def test_WavFake(self):
    #     df_path = self.PATH + self.WavFake
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 0)
    #     self.assertEqual(spoofes, 134266)
    #     self.assertEqual(total, 134266)

    # def test_XMAD(self):
    #     df_path = self.PATH + self.XMAD
    #     df = pl.read_csv(df_path)
    #     bonafides, spoofes, total = compute_labels(df)
    #     self.assertEqual(bonafides, 160656)
    #     self.assertEqual(spoofes, 207429)
    #     self.assertEqual(total, 207429 + 160656)
    #     self.assertEqual(return_labels(df, "/ar/commonvoice-ar/fake/common_voice_ar_19058345.wav"), 0)
    #     self.assertEqual(return_labels(df, "/zh/commonvoice-zh/fake/common_voice_zh-CN_36873210.wav"), 0)
    #     self.assertEqual(return_labels(df, "/ar/commonvoice-ar/real/common_voice_ar_19058345.wav"), 1)
    #     self.assertEqual(return_labels(df, "/zh/commonvoice-zh/real/common_voice_zh-CN_36873210.wav"), 1)



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-p', '--path', default="C:/Users/KORALLLL/Desktop/mtuci/sandbox/metadata/")
    args = parser.parse_args()
    MetaDataTest.PATH = args.path


    unittest.main()


    print(sum([
        1000, #add2022 track1 adoption
        893, # add2022 track3 adoption
        27084, # add2022 train
        27084, # add2023 track12 train
        19561, # arabic audio deepfakes
        25380, # asvspoof2019 train
        182357, # asvspoof5 train
        106563, # cd add train
        347496, # cfad
        1205196, # codec fake train
        138136, # c voice fake
        184319, # dataset spoof multilingual nda train
        118381, # decro
        4425 + 628, # deep voice
        1980, # deepfake eval 2024 train
        204200, # df aad train
        183400, # ddsd
        70000, # difssd
        11, # elabs1
        47, # elabs2
        1388, # elabs3
        2800, # elabs4 10
        24, # elabs11
        182, # elabs12
        1347 + 524, # elabs13
        4266, # elabs14
        27300, # emofake train
        36000, # emospoof
        69316, # fake or real train
        50000, # fmfcc
        47575, # gemini flash
        0, # j_spaw
        16000 * 3 + 10000 + 22816, # latina voice
        7920 * 7, # libri voc train
        52500, # masri
        493669, # mailabs
        201000, # mlaad
        7961 * 2 + 11032, # odss
        73583 + 128195, # pyara
        62700, # samromour
        255940 + 2109416 + 58806, # shifty speech
        188392 + 43004 + 800 + 24634, # speech2latex 
        288994 + 2514072 + 1286961, # speech fake
        1495437, # spmis
        2687293- 1, # spoofceleb
        79120, # timit
        6298, # tonespeak train
        700, # tonespeak dev
        1092009, # voxceleb2
        190040 + 12510, # voxceleb spoof 
        134266, #wavfake
        207429 + 160656 #xmad
    ]))