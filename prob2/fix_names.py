names = open('TrainingNames.txt').read().strip().split('\n')
extra = [
    'Bibhuti','Bhubaneswar','Kalicharan','Purshotam','Tribhuvan','Shivendra',
    'Indrajeet','Chandrashekhar','Madhavrao','Padmanabh','Vishwambhar','Shankarrao',
    'Kashinath','Vithoba','Siddeshwar','Mallikarjun','Basavaraj','Ningappa',
    'Hanumappa','Channappa','Muttappa','Gurubasappa','Mahalingappa','Shivaputra',
    'Virupaksha','Sangameshwar','Manjanath','Sudarshan','Madhusudan','Nandkishore',
    'Ghanashyam','Giridhar','Ramgopal','Shyamsunder','Bansilal','Chhotalal',
    'Mohanlal','Kantilal','Harilal','Ghanshyamlal','Ratanlal','Moolchand',
    'Hukumchand','Dhannalal','Pannalal','Phoolchand','Kishanlal','Govardhan',
    'Tulsiram','Sitaram','Jairam','Balram','Ramcharan','Bhagwan','Ishwar',
    'Omveer','Mahaveer','Rajveer','Balveer','Jaiveer','Udaiveer','Narveer',
    'Dharveer','Prithviraj','Suryadev','Chandradev','Indradev','Brijnandan',
    'Girdhari','Murlidhar','Mohandas','Govindas','Haridas','Sevadas','Satish',
    'Paritosh','Santosh','Vinayak','Ganapati','Dattatreya','Raghavendra',
    'Madhwacharya','Shankaracharya','Ramanujacharya','Satyanarayana','Padmanabhan',
    'Vasudevan','Gopinath','Jagadish','Chandrababu','Lakshminarasimha',
    'Satyamurthy','Thyagaraja','Seshagiri','Venugopala','Ramakrishnan',
    'Subrahmanyam','Balasubramanian','Ananthapadmanabhan','Ramaswamy',
    'Krishnaswamy','Visweswaran','Sivasubramanian','Jayaraman','Natarajan',
    'Sundaram','Gopalakrishnan','Chandrasekharan','Padmanaban','Vaidyanathan',
    'Lakshmanan','Chidambaram','Tirumalai','Rajagopalan','Seshadri',
    'Vaitheeswaran','Ranganathan','Palaniswamy','Shanmugam','Murugesan',
    'Senthilkumar','Tamilselvan','Arulkumar','Manikandan','Karthikeyan',
    'Dhanushkodi','Alagappan','Ponnuswamy','Chellappan','Velmurugan',
    'Ezhilarasan','Jeyapaul','Mariappan','Chinnaswamy','Thangavel','Periyasamy',
    'Karuppaiah','Kalyanasundaram','Ramasamy','Parthasarathy','Krishnamoorthy',
    'Venkataraman','Swaminathan','Rengaswamy','Deivanayagam','Meenakshisundaram',
    'Kamalakannan','Selvakumar','Saravanan','Balamurugan','Anbarasan','Elangovan',
    'Ilayaraja','Bharathiraja','Kamalhaasan','Rajinikanth','Sivakumar',
    'Vijayakanth','Prabhu','Vikraman','Cheran','Dhanush','Suriya','Karthi',
    'Simbu','Jayam','Jiiva','Udhayanidhi','Santhanam','Vadivelu','Goundamani',
    'Nagesh','Cho','Karunanidhi','Annadurai','Periyar','Bharathiyar',
    'Thiruvalluvar','Avvaiyar'
]
names.extend(extra)
seen = set()
unique = []
for n in names:
    n = n.strip()
    if n and n.lower() not in seen:
        seen.add(n.lower())
        unique.append(n)
print(f'Unique names: {len(unique)}')
with open('TrainingNames.txt', 'w') as f:
    for n in unique[:1000]:
        f.write(n + '\n')
print('Written:', min(len(unique), 1000))
