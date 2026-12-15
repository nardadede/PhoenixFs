# PhoenixFS

PhoenixFS, MBR bölümlü FAT32 disk imajlarında silinmiş JPEG fotoğraflarını arayan bir Python komut satırı aracıdır. İmajı salt okunur açar ve kurtardığı her adayı ayrı bir dosyaya yazar. Dizin kaydı silinmiş olsa bile boş kümelerdeki JPEG imzalarını tarayabilir.

## Kullanım

Python 3.10 veya üzeri gerekir. Kurtarma için Python standart kütüphanesi yeterlidir. Depoyu indirdikten sonra proje dizininde çalıştırın.

~~~powershell
py -m src.phoenixFs .\disk.img .\kurtarilan
~~~

Girdi olarak diskin tamamını içeren bir imaj, çıktı olarak henüz mevcut olmayan bir klasör seçin. Kurtarılan dosyaları kaynak diskin dışında tutun.

~~~text
p1-c7-1.jpg  clusters=(7, 3)  source=directory
Recovered 1 candidate(s).
~~~

Bu örnekte fotoğraf birinci bölümdeki 7 ve 3 numaralı kümelerden birleştirildi. Başlangıç kümesi ve dosya boyutu kök dizindeki silinmiş bir JPG kaydıyla eşleştiğinde araç `source=directory`, diğer durumlarda `source=signature` yazar.

## Tarama seçenekleri

Araç önce etkin FAT tablosunda boş görünen ardışık kümeleri tarar. Ardışık dosyalarda küme sayısı sınırı yoktur. Eksik kalan JPEG başlangıçları için sıfırdan farklı veri içeren boş kümeleri farklı sıralarla dener. Her adımda JPEG yapısını kontrol eder ve geçersiz sıraları eler.

| Seçenek | Varsayılan | İşlev |
| --- | --- | --- |
| `--max-clusters` | 3 | Parçalı bir dosya için en fazla kaç küme birleştirileceğini belirler. 1 ile yalnızca ardışık tarama yapılır. |
| `--max-attempts` | 20000 | Her bölümde parçalı arama sırasında denenecek toplam küme ekleme sayısını sınırlar. |
| `--sector-size` | 512 | MBR adreslemesinde kullanılan mantıksal sektör boyutunu bayt olarak belirtir. 512 ve 4096 desteklenir. |

Parçalı aramayı genişletmek için yeni bir çıktı klasörüyle tekrar çalıştırın.

~~~powershell
py -m src.phoenixFs .\disk.img .\ikinci-tarama --max-clusters 5 --max-attempts 50000
~~~

Çıkış kodu 0, taramanın seçilen sınırlar içinde tamamlandığını gösterir. Dosya veya imaj hatasında kod 1 döner. Deneme sınırı dolduğunda araç uyarı verir ve kod 2 döner. Önceden yazılmış dosyalar korunur.

## Kapsam ve sınırlar

- Tek taramalı baseline JPEG yapısı doğrulanır. Progressive JPEG, PNG, NTFS, GPT ve bölüm tablosu içermeyen ham birimler desteklenmez.
- Silinmiş dosya kayıtları yalnızca kök dizinden okunur. İmza taraması bölümdeki tüm boş küme aralıklarını kapsar.
- Yapısal olarak geçerli bir aday eksik olabilir veya farklı fotoğraflardan parçalar içerebilir. Özellikle parçalı dosyaların içeriğini kontrol edin. Üzerine yazılmış veriler geri getirilemez.

## Testler

~~~powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install pytest
.\.venv\Scripts\python.exe -m pytest -q
~~~

Uçtan uca testler geçici FAT32 imajları oluşturur, aracı komut satırından çalıştırır ve kurtarılan dosyaları kaynak verilerle bayt bayt karşılaştırır.
