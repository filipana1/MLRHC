#include <stdlib.h>
#include <fstream>
#include <iostream>
#include <math.h>
#include <string>
#include <cstring>
#include <cstdlib>


struct TrainItem{
   int *classAttr;
   double *attr;
   int attrP1;
   double dist;
};

struct Representative{
   int *labels;
   double *attr;
   double *sumR;
   TrainItem *data;
   int dataCounter;
   bool homogeneous;
   bool noneItemFlag;
};

unsigned long long int kmeansComputations;
int ATTRIBUTES;
int CLASSES;
int *mx;

using namespace std;


int findMaxMX();
void readTrainData(TrainItem[], char[], int);
void readTrainData2(TrainItem[], char[], int);
bool checkIfHomogenous(Representative);
int DistancesComputationKMeans(TrainItem&, Representative[], int, int);
void initial_kMeans(TrainItem[], Representative[], int);
void kMeans(Representative, Representative[], int&);
void setInitialClassesCentroid(TrainItem[], Representative[], int);
int countLinesAttrs(char[], int&, int&);


int main(int argc, char *argv[]){
   TrainItem *TrD;
   Representative *Repr;
   int f, i, j, c, back;
   int dataNumV;
   int sumc=0, sumd=0;

   if (argc != 5){
      cout<<"ERROR. Number of parameters"<<endl;
      return 1;
   }

   char *fileName = (char*) malloc( sizeof(char) * strlen(argv[1])+2);
   char *fileName2 = (char*) malloc( sizeof(char) * strlen(argv[2])+2);

   strcpy(fileName,argv[1]);
   strcat(fileName,"X");
   strcpy(fileName2,argv[2]);
   strcat(fileName2,"X");

   if (!isdigit(*argv[3])){
      cout<<"ERROR. Folds number must be numeric"<<endl;
      return 1;
   }
   int FOLDS=atoi(argv[3]);
   if (FOLDS < 1){
       cout<<"Error: number of FOLDS"<<endl;
       return 1;
   }
   if (!isdigit(*argv[4])){
      cout<<"ERROR. labels must be numeric"<<endl;
      return 1;
   }
   CLASSES=atoi(argv[4]);

   if (CLASSES < 1){
       cout<<"Error: number of labels"<<endl;
       return 1;
   }

   for (f=1; f<=FOLDS; f++){
      cout<<"Folds:"<<f<<endl;

      fileName[strlen(fileName)-1]=f+'0';
      fileName2[strlen(fileName2)-1]=f+'0';

      if (countLinesAttrs(fileName,dataNumV,ATTRIBUTES)){
         cout<<"File "<<fileName<<" does not exist"<<endl;
         return 1;
      }

      kmeansComputations=0;

	  TrD = new TrainItem[dataNumV];
      Repr = new Representative[dataNumV];

	  for (i=0; i<dataNumV; i++){
		TrD[i].attr = new double[ATTRIBUTES];
		TrD[i].classAttr = new int[CLASSES];
	  }

      readTrainData2(TrD, fileName, dataNumV);
      setInitialClassesCentroid(TrD, Repr, dataNumV);
      initial_kMeans(TrD, Repr, dataNumV);
      back=CLASSES;

      ofstream o;
      o.open(fileName2);

      i=0;
      c=0;

      while (i < back){
         if ((!Repr[i].homogeneous) && (Repr[i].dataCounter>1)){
            kMeans(Repr[i], Repr, back);
         }
         else if (Repr[i].homogeneous){
            if (Repr[i].dataCounter>0){
               c++;
               for (j=0; j<ATTRIBUTES; j++){
                  o<<Repr[i].attr[j]<<",";
               }
               for (j=0; j<CLASSES; j++){
				 if (j < CLASSES-1)
					o<<Repr[i].labels[j]<<",";
				else
				    o<<Repr[i].labels[j]<<endl;
			   }
            }
         }
         i++;
      }

      o.close();

	  int j;
      for (j=0; j<dataNumV; j++){
		  delete TrD[j].classAttr;
		  delete TrD[j].attr;
	  }
      delete []TrD;
      for (j=0; j<i; j++){
		  delete[] Repr[j].labels;
		  delete[] Repr[j].attr;
		  delete[] Repr[j].data;
	  }
      delete []Repr;



      if (f == 1){
         cout<<"Classes: "<<CLASSES<<endl;
         cout<<"Attributes: "<<ATTRIBUTES<<endl;
         cout<<"Data counter: "<<dataNumV<<endl;
      }
      cout<<"Prototypes: "<<c<<endl;
      cout<<"Distance computations: "<<kmeansComputations<<endl;
      sumc += c;
      sumd += kmeansComputations;
   }
   cout.precision(3);
   cout.setf(ios::fixed);
   cout<<endl;
   cout<<"Avg. prototypes: "<<(double)sumc/(double)FOLDS<<endl;
   cout<<"Avg. Reduction rate: "<<(double)(1-((double)sumc/
   (double)FOLDS/(double)dataNumV))*100<<endl;
   cout<<"Avg. distance computations: "<<(double)sumd/(double)FOLDS<<endl;

   return 0;
}


void setInitialClassesCentroid(TrainItem TrD[], Representative R[],
int dataNumV){
   int c, i, j;
   double **sumAttr;

   mx = new int[CLASSES];
   sumAttr = new double* [CLASSES];

   for (i=0; i<CLASSES; i++){
      sumAttr[i] = new double[ATTRIBUTES];
      mx[i]=0;
      for (j=0; j<ATTRIBUTES; j++){
         sumAttr[i][j]=0;
      }
   }

   for (i=0; i<dataNumV; i++){
	  for (c=0; c<CLASSES; c++){
		 if (TrD[i].classAttr[c] == 1){
			for (j=0; j<ATTRIBUTES; j++){
				sumAttr[c][j] += TrD[i].attr[j];
			}
		 }
		 mx[c] += TrD[i].classAttr[c];
	  }
   }

   for (i=0; i<CLASSES; i++){
      if (mx[i] > 0){
         R[i].noneItemFlag = false;
         R[i].data = new TrainItem[dataNumV];
         R[i].attr = new double[ATTRIBUTES];
         R[i].sumR = new double[ATTRIBUTES];
         for (j=0; j<ATTRIBUTES; j++){
            R[i].attr[j] = (double)sumAttr[i][j] / (double)mx[i];
         }
      }
      else{
        R[i].noneItemFlag = true;
      }
   }

   delete []sumAttr;
}


void kMeans(Representative R, Representative *Repr, int &back){
   int c, i, j, beg, pos;
   bool kmf;

   static double **sumAttr;
   static int *mx2;

   mx2 = new int[CLASSES];
   sumAttr = new double* [CLASSES];

   beg=back;

   for (i=0; i<CLASSES; i++){
      sumAttr[i] = new double[ATTRIBUTES];
      mx2[i]=0;
      for (j=0; j<ATTRIBUTES; j++){
         sumAttr[i][j]=0;
      }
   }

   for (i=0; i<R.dataCounter; i++){
	  for (c=0; c<CLASSES; c++){
		 if (R.data[i].classAttr[c] == 1){
			for (j=0; j<ATTRIBUTES; j++){
				sumAttr[c][j] += R.data[i].attr[j];
			}
		 }
		 mx2[c] += R.data[i].classAttr[c];
	  }
   }

   for (i=0; i<CLASSES; i++){

      if (mx2[i] > 0){
         Repr[back].noneItemFlag = false;
         Repr[back].data = new TrainItem[R.dataCounter];
         Repr[back].attr = new double[ATTRIBUTES];
         Repr[back].sumR = new double[ATTRIBUTES];
         for (j=0; j<ATTRIBUTES; j++){
            Repr[back].attr[j] = (double)sumAttr[i][j] / (double)mx2[i];
         }
         back++;
      }
   }


  delete []sumAttr;
  delete [] mx2;

   for (i=0; i<R.dataCounter; i++){
      R.data[i].attrP1=-1;
   }

   do{
      kmf=0;
      for (i=beg; i<back; i++){
         Repr[i].dataCounter=0;
         for (j=0; j<ATTRIBUTES; j++){
            Repr[i].sumR[j]=0;
         }
      }

      for (i=0; i<R.dataCounter; i++){
         pos = DistancesComputationKMeans(R.data[i], Repr, beg, back);
         if (pos == -1){cout<<"-1"<<endl;continue;}

         Repr[pos].data[Repr[pos].dataCounter] = R.data[i];
         Repr[pos].dataCounter++;
         if (R.data[i].attrP1 != pos){
            R.data[i].attrP1=pos;
            kmf=1;
         }
         for (j=0; j<ATTRIBUTES; j++){
            Repr[pos].sumR[j]+=(double)R.data[i].attr[j];
         }
      }

      for (i=beg; i<back; i++){
         if (Repr[i].dataCounter>0){
            for (j=0; j<ATTRIBUTES; j++){
               Repr[i].attr[j]=((double)Repr[i].sumR[j] / 
			   (double)Repr[i].dataCounter);
            }
         }
      }
   }
   while (kmf != 0);

   for (i=beg; i<back; i++){
	  Repr[i].labels = new int[CLASSES];
	  for (j = 0; j<CLASSES; j++){
		Repr[i].labels[j]=0;
	  }
      Repr[i].homogeneous = checkIfHomogenous(Repr[i]);
   }
}

void initial_kMeans(TrainItem TrD[], Representative Repr[], int dataNumV){
   bool kmf;
   int i, j, pos;

   for (i=0; i<dataNumV; i++){
      TrD[i].attrP1=-1;
   }

   do{
      kmf=0;
      for (i=0; i<CLASSES; i++){
         Repr[i].dataCounter=0;
         if (Repr[i].noneItemFlag){
            continue;
         }
         for (j=0; j<ATTRIBUTES; j++){
            Repr[i].sumR[j]=0;
         }
      }

      for (i=0; i<dataNumV; i++){
         pos = DistancesComputationKMeans(TrD[i], Repr, 0, CLASSES);
         Repr[pos].data[Repr[pos].dataCounter] = TrD[i];
         Repr[pos].dataCounter++;
         if (TrD[i].attrP1 != pos){
            TrD[i].attrP1=pos;
            kmf=1;
         }
         for (j=0; j<ATTRIBUTES;j++){
            Repr[pos].sumR[j]+=TrD[i].attr[j];
         }
      }

      for (i=0; i<CLASSES; i++){
         if (Repr[i].dataCounter>0){
            for (j=0; j<ATTRIBUTES; j++){
               Repr[i].attr[j]=((double)Repr[i].sumR[j]/
			   (double)Repr[i].dataCounter);
            }
         }
      }

   } while (kmf != 0);

   for (i=0; i<CLASSES; i++){
	  Repr[i].labels = new int[CLASSES];
	  for (j = 0; j<CLASSES; j++){
		Repr[i].labels[j]=0;
	  }
      Repr[i].homogeneous = checkIfHomogenous(Repr[i]);
   }

}

int DistancesComputationKMeans(TrainItem &ti, Representative Repr[],
int b, int e){
   int pos=-1, k, j, m;
   float min, u, x;
   float *dist;
   bool minInit = false;

   dist = new float[e-b+1];

   for (k=b; k<e; k++){
      if (Repr[k].noneItemFlag){
         continue;
      }
      kmeansComputations++;
      x=0;
      for (j=0; j<ATTRIBUTES; j++){
         u = (float)ti.attr[j] - (float)Repr[k].attr[j];
         x=x + u * u;
      }
      dist[k-b]=x;
      if (!minInit){
         min = dist[k-b];
         pos=k;
         minInit = true;
      }

      if (dist[k-b]<min){
         min=dist[k-b];
         pos=k;
      }
   }
   ti.dist = min;

   if (e-b > 2){
	  delete [] dist;
      return pos;
   }
   else {
      m=0;
      for (k=0; k<e-b; k++){
          if (dist[k] == min) {
             m++;
          }
      }
      delete [] dist;
      if (m==1){
         return pos;
      }
      else{
         int n = rand() % 2;
         if (n == 0)
            return pos;
         else
            return pos+1;
      }
   }
}




void readTrainData2(TrainItem trainData[], char fileName[], int n){
   int i,j;

   ifstream dat;
   dat.open(fileName);

   for (i=0; i<n; i++){
      for (j=0; j<ATTRIBUTES; j++){
         dat>>trainData[i].attr[j];
      }
      for (j=0; j<CLASSES; j++){
		dat>>trainData[i].classAttr[j];
	  }
   }
   dat.close();
}

bool checkIfHomogenous(Representative R){
   int i,p;
   if (R.dataCounter <= 1){
	  p = findMaxMX();
      R.labels[p] = 1;
      return true;
   }

   int j;
   int *cl = new int[CLASSES];
   for (i = 0; i<CLASSES; i++){
	   cl[i] = 0;
   }

   for (i=0; i<R.dataCounter; i++){
	   for (j = 0; j<CLASSES; j++){
		   cl[j] += R.data[i].classAttr[j];
	   }
   }

   int plithos = 0;

   for (i = 0; i<CLASSES; i++){
      if (cl[i] == R.dataCounter){
		  p = i;
		  plithos++;
	  }
   }

   if (plithos == 0){
	   return false;
   }
   if (plithos == 1) {
 	  R.labels[p] = 1;
 	  return true;
   }

   p = findMaxMX();
   R.labels[p] = 1;

   return true;
}

int findMaxMX(){
   int i, max = mx[0];
   int p = 0;
   for (i = 1; i<CLASSES; i++){
	  if (mx[i] > max){
		max = mx[i];
		p=i;
	  }
   }
   return p;
}

int countLinesAttrs(char fileName[], int &lines, int &attrs){
   int i, c;

   ifstream dat;
   dat.open(fileName);

   if (!dat){
      return 1;
   }

   string lline;

   getline(dat, lline);
   c=0;
   for (i=0; i<(int)lline.length(); i++){
      if (lline[i] == '\t'){
         c++;
      }
   }
   dat.close();
   attrs = c+1;

   attrs = attrs - CLASSES;

   dat.open(fileName);
   i=0;
   while (!dat.eof()){
      getline(dat, lline);
      i++;
   }

   lines = i-1;
   dat.close();
   return 0;
}

