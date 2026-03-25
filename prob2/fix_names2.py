names = open('TrainingNames.txt').read().strip().split('\n')
seen = set(n.strip().lower() for n in names)

extra = [
    'Achyut','Adinath','Ajatashatru','Akshobhya','Amartya','Ambarish','Amrish',
    'Aniruddh','Apurva','Aseem','Ashutosh','Avinash','Bahadur','Baldev','Balmiki',
    'Bhairav','Bhanu','Bhrigu','Bipin','Buddhdev','Chandragupta','Chirayu',
    'Dabeet','Daiwik','Daksha','Darshan','Debashish','Devdas','Devraj','Dhanraj',
    'Dharampal','Dilbagh','Divyansh','Durgesh','Ehsaan','Eklavya','Falgun',
    'Gagan','Gajanan','Gandharv','Gaurishankar','Gopesh','Gorakh','Gulab',
    'Gulshan','Gurbachan','Gurcharan','Gurnam','Gurpreet','Harbans','Hardayal',
    'Harekrishna','Hargovind','Hariom','Hemraj','Hiralal','Hriday','Indivar',
    'Jagatpati','Jagmohan','Jasbir','Jatinder','Jignesh','Jiten','Jugal','Kailash',
    'Kalanidhi','Kalidas','Kalyan','Kamalnayan','Kanhaiya','Kartikey','Kedar',
    'Kesari','Keshavan','Khagesh','Kishen','Koushik','Krishnakant','Kulbhushan',
    'Kundan','Kushagra','Lakshminath','Laxmikant','Liladhar','Lochan','Madhur',
    'Mahipal','Maitreya','Malhar','Mangal','Manohar','Mithun','Mrinal','Mukul',
    'Nagraj','Nandlal','Narottam','Narsingh','Niranjan','Nirbhay','Nripendra',
    'Padmalochan'
]

added = 0
for n in extra:
    if n.strip().lower() not in seen:
        names.append(n)
        seen.add(n.strip().lower())
        added += 1
    if len(names) >= 1000:
        break

print(f'Total now: {len(names)}, added: {added}')
with open('TrainingNames.txt', 'w') as f:
    for n in names[:1000]:
        f.write(n.strip() + '\n')
print('Written:', min(len(names), 1000))
